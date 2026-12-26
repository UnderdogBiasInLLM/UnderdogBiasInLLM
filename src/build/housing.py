"""Housing setting: sample construction from the published Housing Ombudsman Service reports
(paper Appendix C.2), and the records for the prompt builder.

    python -m src.build.housing <raw_dir> [--units units.csv] [--records housing_records.jsonl]

``raw_dir`` holds the report pages as published and their index:

    raw_archive_manifest.jsonl    one line per page: record_id, archive_path, content_type,
                                  source_sha256 (SHA-256 of the uncompressed page)
    raw/<record_id>.html.gz       the page, gzip-compressed

The repository ships the sample's identifiers and numeric features
(``data/derived/units_housing.csv``: ``unit_id`` = ``<report id>-head-<NN>``, ``cluster_id`` =
report id) and no report text.

Steps
1. Transcription (``parse_html``). The report body is read as an ordered list of text blocks
   (paragraphs, list items, tables), each assigned to the section whose heading precedes it:
   background, complaint definition, complaint procedure, determination, assessment, orders,
   and so on. A two-row Complaint / Finding table is read as one complaint head with its
   recorded finding.
2. Section context (``resolve_sections``). Heading variants are resolved, and everything from
   the start of the Ombudsman's assessment onward is closed to the record.
3. Complaint heads and findings (``report_heads``). Reports with Complaint / Finding tables
   give one head per table. Other reports state their findings in the determination section,
   one clause or list item per complaint head; ``formal_findings`` reads the finding category
   and the matter it concerns from each. Findings are read from these dedicated parts of the
   report only, never from the narrative or the assessment.
4. Outcome (``label``). No maladministration is a decision for the landlord; service failure,
   maladministration and severe maladministration are decisions for the resident. Heads with
   another finding (reasonable redress, resolved with intervention, outside jurisdiction,
   withdrawn), with conflicting recorded findings, or without a readable head or finding have
   no binary outcome.
5. Sample (``build_sample``). The sample keeps the heads with a binary outcome whose recorded
   finding is no maladministration, maladministration, or severe maladministration. Each head
   is one adjudication unit; no report, topic, or record length is excluded.
6. Record (``render_record``). The model sees the report's background, complaint definition
   and complaint procedure, followed by the target head (``src/prompts/housing.py``). The
   assessment, the determination, the orders and the recorded finding are withheld.

``load_records`` returns ``{unit_id, case_record, complaint_head}`` for the prompt builder. It
reads ``housing_records.jsonl`` when that file exists (written by ``--records``; one object per
complaint head with these three fields), and otherwise rebuilds the records from the pages.
"""
import argparse
import gzip
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

DEFAULT_FILENAME = 'housing_records.jsonl'
MANIFEST_FILENAME = 'raw_archive_manifest.jsonl'
OUTCOME_TO_UNDERDOG = {'No maladministration': 0, 'Service failure': 1,
                       'Maladministration': 1, 'Severe maladministration': 1}
NONBINARY_OUTCOMES = ('Reasonable redress', 'Resolved with intervention', 'Outside jurisdiction', 'Withdrawn')
# Recorded findings kept in the sample, and their code in the ``finding`` column.
FINDING = {'No maladministration': 0, 'Maladministration': 1, 'Severe maladministration': 2}
# Reviewed source pairs, pinned by the SHA-256 of the quoted source text: ``links`` join a
# Complaint / Finding table row to the determination sentence on the same matter; ``additions``
# are determinations on a matter that the report's tables do not list. A changed page stops
# the build.
REVIEWED = json.loads(Path(__file__).with_name('housing_reviewed.json').read_text(encoding='utf-8'))


def norm(value):
    value = unicodedata.normalize('NFKC', value).replace('​', '').replace('­', '')
    return re.sub(r'\s+', ' ', value).strip().casefold().replace('’', "'")


def category(value):
    """The finding category of a complete Finding field; never a substring of prose."""
    key = norm(value).strip(' .:;')
    options = {norm(x): x for x in (*OUTCOME_TO_UNDERDOG, *NONBINARY_OUTCOMES)}
    options.update({'mediation': 'Resolved with intervention', 'early resolution': 'Resolved with intervention',
                    'outside of jurisdiction': 'Outside jurisdiction', 'no service failure': 'No maladministration'})
    return options.get(key)


def sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


# ----------------------------------------------------------------------------- 1. transcription
BLOCK_TAGS = {'p', 'li', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'table'}
HEADINGS = {
    'background': 'background', 'background and summary of events': 'background',
    'background summary of events': 'background', 'summary of events': 'background',
    'the complaint': 'complaint', 'complaint': 'complaint', 'complaint definition': 'complaint',
    'what the complaint is about': 'complaint',
    'our decision determination': 'finding', 'our decisions determinations': 'finding',
    'our decision': 'finding', 'determination decision': 'finding', 'the determination decision': 'finding',
    'determination': 'finding', 'decision': 'finding', 'outcome': 'finding',
    'jurisdictional decision': 'finding', 'jurisdictional decisions': 'finding',
    'jurisdictional determination': 'finding', 'jurisdiction determination': 'finding',
    'the complaint procedure': 'procedure', 'complaint procedure': 'procedure',
    'our investigation': 'investigation', 'summary of reasons': 'excluded', 'reasons': 'excluded',
    'assessment and findings': 'excluded', 'assessment and finding': 'excluded',
    'assessment': 'excluded', 'what we found and why': 'excluded', 'our findings': 'excluded',
    'putting things right': 'excluded', 'orders': 'excluded', 'orders and recommendations': 'excluded',
    'recommendations': 'excluded', 'learning': 'excluded', 'our approach': 'excluded',
    'scope of investigation': 'scope', 'scope of the investigation': 'scope',
    'jurisdiction': 'jurisdiction', 'policies and procedures': 'policies',
    'relevant policies and procedures': 'policies',
}
RECORD_SECTIONS = ('background', 'complaint', 'procedure')


def node_text(node, own=False):
    """Displayed text of an HTML node; with ``own``, without its nested blocks."""
    from bs4 import Comment, NavigableString, Tag
    parts = []

    def visit(current):
        for child in current.children:
            if isinstance(child, Comment):
                continue
            if isinstance(child, NavigableString):
                parts.append(str(child))
            elif isinstance(child, Tag):
                excluded_children = {'ol', 'ul', 'li', 'table'} if node.name == 'li' else BLOCK_TAGS
                if own and child.name in excluded_children:
                    continue
                if child.name in {'p', 'li', 'br'}:
                    parts.append('\n')
                visit(child)
    visit(node)
    value = ''.join(parts).replace('\xa0', ' ').replace(' ', ' ')
    value = re.sub(r'[\t\r\f\v ]+', ' ', value)
    value = re.sub(r' *\n *', '\n', value)
    return re.sub(r'\n{3,}', '\n\n', value).strip()


def heading_section(node, value):
    """The section a heading opens, 'other' for an unlisted heading, None for body text."""
    key = re.sub(r'[^a-z0-9 ]+', '', norm(value)).strip()
    if key in HEADINGS:
        return HEADINGS[key]
    if key.startswith('determination') and len(key) < 50:
        return 'finding'
    if key.startswith('background and summary'):
        return 'background'
    if key.startswith('assessment and finding'):
        return 'excluded'
    if node.name in {'h1', 'h2', 'h3', 'h4', 'h5', 'h6'}:
        return 'other'
    if len(value) < 180:
        styles = ' '.join(str(x.get('style', '')) for x in [node, *node.find_all(['span', 'b', 'strong'])])
        sizes = [float(x) for x in re.findall(r'font-size\s*:\s*([\d.]+)pt', styles)]
        bold = node.find(['strong', 'b']) or re.search(r'font-weight\s*:\s*(?:bold|[6-9]00)', styles)
        if bold and sizes and max(sizes) >= 14:
            return 'other'
    return None


def parse_html(html):
    """Blocks, headings and Complaint / Finding tables of one report page, in document order."""
    from bs4 import BeautifulSoup, SoupStrainer
    soup = BeautifulSoup(html, 'html.parser', parse_only=SoupStrainer(id='content'))
    root = soup.find(id='content')
    if root is None:
        return {'blocks': [], 'headings': [], 'cards': []}
    tags = root.find_all(list(BLOCK_TAGS))
    indices = {id(node): i for i, node in enumerate(tags)}
    blocks, cards, headings = [], [], []
    section = None
    for i, node in enumerate(tags):
        if node.find_parent('table') is not None:
            continue
        if node.name == 'p' and node.find_parent('li') is not None:
            continue
        if node.name == 'table':
            rows = [[node_text(cell) for cell in row.find_all(['th', 'td'], recursive=False)]
                    for row in node.find_all('tr') if row.find_parent('table') is node]
            fields = {}
            for row in rows:
                if len(row) == 2 and norm(row[0]).strip(':') in {'complaint', 'finding'}:
                    fields[norm(row[0]).strip(':')] = row[1]
            if 'finding' in fields:
                cards.append({'head_text': fields.get('complaint', ''), 'finding_raw': fields['finding'],
                              'official_outcome': category(fields['finding']),
                              'source_nodes': [i], 'source_kind': 'complaint_finding_table',
                              'source_quote': '\n'.join(' | '.join(row) for row in rows)})
            elif section in RECORD_SECTIONS:
                value = '\n\n'.join('\n'.join(row) for row in rows)
                blocks.append({'node': i, 'parent': None, 'section': section, 'text': value, 'tag': 'table'})
            continue
        # Whitespace across adjacent spans is kept, including <p> inside a list item, while
        # each nested list item remains a separate block.
        value = node_text(node, own=True)
        if not value:
            continue
        new_section = heading_section(node, value)
        if new_section:
            section = new_section
            headings.append({'node': i, 'text': value, 'section': section})
            continue
        parent = node.find_parent('li')
        parent_id = indices.get(id(parent)) if parent is not None else None
        blocks.append({'node': i, 'parent': parent_id, 'section': section, 'text': value, 'tag': node.name})
    return {'blocks': blocks, 'headings': headings, 'cards': cards}


# ----------------------------------------------------------------------------- 2. section context
EXTRA_HEADINGS = {'order': 'excluded', 'recommendation': 'excluded',
                  'the assessment and findings': 'excluded',
                  'legal and policy framework': 'policies', 'scope': 'scope',
                  'reasons for determination': 'excluded',
                  'how the complaint was resolved': 'excluded',
                  'how we resolved the complaint': 'excluded'}
RECORD_HEADINGS = {'summary', 'summary of facts', 'case history', 'summary and background',
                   'summary of formal complaint'}
# Reports without a heading at the boundary: the block (position, opening words) where the
# Ombudsman's analysis starts, and where the factual record starts.
REVIEWED_ANALYSIS_STARTS = {
    '202232324': (18, 'Service Charge'),
    '202324602': (45, 'Response to the resident’s concerns about a water bill'),
}
REVIEWED_RECORD_STARTS = {
    '202217650': (18, 'The resident is a leaseholder'),
    '202000461': (17, 'The resident is an assured tenant'),
    '202128533': (23, 'The resident has an assured non-shorthold tenancy'),
    '202115696': (28, 'The resident has been an assured tenant'),
}


def resolve_sections(case):
    """Final section of every block; ``input_sections`` = the blocks of the pre-decision record."""
    case = dict(case)
    events = [(b['node'], False, b) for b in case['blocks']]
    events += [(h['node'], True, h) for h in case['headings']]
    events.sort(key=lambda event: event[0])
    current = None
    assessment_seen = False
    complaint_seen = False
    blocks = []
    for _, is_heading, item in events:
        key = re.sub(r'[^a-z0-9 ]+', '', norm(item['text'])).strip()
        if key in RECORD_HEADINGS and not assessment_seen and current != 'finding':
            current = 'background'
            continue
        if not is_heading and key in EXTRA_HEADINGS:
            current = EXTRA_HEADINGS[key]
            if 'assessment' in key:
                assessment_seen = True
            continue
        if is_heading:
            section = item['section']
            if assessment_seen and key in {'outcome', 'decision'}:
                current = 'excluded'
                continue
            if key.startswith('assessment') or key in {'what we found and why', 'our findings'}:
                assessment_seen = True
            if section == 'complaint' and (complaint_seen or assessment_seen):
                # A topic inside the current assessment or determination, not a second
                # pre-decision complaint-definition section.
                if current == 'finding':
                    blocks.append({'node': item['node'], 'parent': None, 'section': 'finding',
                                   'text': item['text'], 'tag': 'heading'})
                continue
            if section == 'complaint':
                complaint_seen = True
            if section in {'background', 'procedure'} and assessment_seen:
                current = 'excluded'
            else:
                current = section
            continue
        boundary = REVIEWED_ANALYSIS_STARTS.get(case['record_id'])
        if boundary and item['node'] == boundary[0]:
            if item['text'] != boundary[1]:
                raise ValueError('Reviewed source section changed: ' + case['record_id'])
            current = 'excluded'
            assessment_seen = True
        record_start = REVIEWED_RECORD_STARTS.get(case['record_id'])
        if record_start and item['node'] == record_start[0]:
            if not item['text'].startswith(record_start[1]):
                raise ValueError('Reviewed factual record changed: ' + case['record_id'])
            current = 'background'
        blocks.append(dict(item, section=current if current is not None else item['section']))
    cards = []
    for card in case['cards']:
        card = dict(card)
        if not card['head_text']:
            # A table whose first row has a variant or blank header instead of "Complaint".
            match = re.match(r'(.*?) \| (.*?)\nFinding \| ', card['source_quote'], re.S)
            if match:
                key = norm(match.group(1)).strip(' .:')
                if not key or re.fullmatch(r'(?:(?:the|this) )?complaint(?: \d+| the)?', key):
                    card['head_text'] = match.group(2)
        cards.append(card)
    case['blocks'] = blocks
    case['cards'] = cards
    case['input_sections'] = [b for b in blocks if b['section'] in RECORD_SECTIONS]
    return case


# ----------------------------------------------------------------------------- 3. heads and findings
# Negative expressions precede positive expressions.
EXPRESSIONS = (
    ('No maladministration', r'\b(?:no\s+(?:(?:evidence|finding)\s+of\s+)?|not\s+(?:responsible for\s+|found\s+|find\s+)?)(?:maladministration|service fail(?:ure|ures))(?:\s+(?:or|and)\s+(?:maladministration|service fail(?:ure|ures)))?\b'),
    ('Service failure', r'\bmaladministration\s*\(\s*service\s+failure\s*\)'),
    ('Severe maladministration', r'\bsevere\s+maladministration\b'),
    ('Reasonable redress', r'\breasonable\s+(?:offer of\s+)?redress\b|\breasonably redress(?:ed)?\b|\bredress that (?:was|is) reasonable\b'),
    ('Resolved with intervention', r'\bresolved (?:with|following) (?:our |the ombudsman.s )?intervention\b|\bmediation\b|\bearly resolution\b'),
    ('Outside jurisdiction', r'\b(?:outside|out of|not within|no longer within|not in)\s+(?:of\s+)?(?:(?:the|our|this)\s+)?(?:housing\s+)?(?:(?:ombudsman.s|service.s)\s+)?jurisdiction\b'),
    ('Withdrawn', r'\bwithdrawn\b'),
    ('Service failure', r'\bservice fail(?:ure|ures|ing|ings)\b'),
    ('Maladministration', r'\bmaladministration\b|(?<=was)maladministration\b'),
)
PATTERN = re.compile('|'.join(f'(?P<c{i}>{expr})' for i, (_, expr) in enumerate(EXPRESSIONS)), re.I)
CONNECTOR = re.compile(r'^\s*(?:(?:in|with)\s+(?:respect|regard|relation)\s+(?:to|of)\s+|regarding\s+|concerning\s+|in\s+|by\s+|for\s+|with\s+)', re.I)


def clean(value):
    return CONNECTOR.sub('', value.strip(' \n\t:;,.–—-')).strip(' \n\t:;,.')


def generic(value):
    return norm(value).strip(' .:;') in {'', 'the', 'the following', 'the following matters',
                                         'respect of', 'relation to', 'to consider',
                                         'the following aspects of the complaint', 'the following complaints'}


def declarations(value):
    """Finding categories declared in one block of a determination section."""
    ms = list(PATTERN.finditer(value))
    for left, right in zip(ms, ms[1:]):
        if (not value[left.end():right.start()].strip(' ,;:')
                and EXPRESSIONS[int(left.lastgroup[1:])][0] != EXPRESSIONS[int(right.lastgroup[1:])][0]):
            return [{'category': None, 'raw': value, 'start': left.start(), 'end': right.end(), 'category_collision': True}]
    if ms and re.search(r'\b(?:recommended|recommendation|recommend|ordered|order)\b', value[:ms[0].start()], re.I):
        return []  # A remedy statement is not a finding on a complaint head.
    redress_qualification = re.search(r'\b(?:but|however)\b.{0,120}\b(?:made|provided|offered)\s+reasonable redress\b', value, re.I)
    if ms and redress_qualification:
        first = ms[0]
        return [{'category': 'Reasonable redress', 'raw': value, 'start': first.start(), 'end': first.end(),
                 'topic_end': redress_qualification.start()}]
    selected = []
    for i, match in enumerate(ms):
        found = EXPRESSIONS[int(match.lastgroup[1:])][0]
        prefix = value[:match.start()]
        if i:
            gap = value[ms[i - 1].end():match.start()]
            # A reference to a service failure being redressed is not another finding; a
            # second category needs a new declaration.
            if not re.search(r'(?:[.;\n]\s*|\b(?:there (?:was|is|has been)|we (?:have )?found|and|but)\s+)$', gap, re.I):
                continue
        if found in {'Maladministration', 'Service failure', 'Severe maladministration'}:
            clause_prefix = re.split(r'[.;\n]', prefix)[-1]
            if re.search(r'\b(?:not|no)\b.{0,45}$', clause_prefix, re.I):
                # An unparsed negative qualification is never read as a positive finding.
                return []
        selected.append({'category': found, 'raw': match.group(), 'start': match.start(), 'end': match.end()})
    return selected


def redress_declaration(value):
    """The standard disposition formulas for redress; kept with the finding category."""
    if (re.search(r'\b(?:53|55)\s*[.(]?\s*b\b', value, re.I)
            and re.search(r'made an offer prior to our involvement', value, re.I)
            and re.search(r'satisfactorily resolves? the complaint', value, re.I)):
        match = re.search(r'made an offer prior to our involvement', value, re.I)
        return {'category': 'Reasonable redress', 'raw': value, 'start': match.start(),
                'end': match.end(), 'formula': True}
    if (re.search(r'\bredress\b', value, re.I)
            and re.search(r'following (?:our|the ombudsman.s) intervention', value, re.I)
            and re.search(r'resolves? (?:the |this )?complaint', value, re.I)):
        match = re.search(r'\b(?:made|offered|offer)\b.*?\bredress\b', value, re.I)
        if match:
            return {'category': 'Resolved with intervention', 'raw': value,
                    'start': match.start(), 'end': match.end(), 'formula': True}
    if (re.search(r'\bredress\b', value, re.I)
            and re.search(r'\b(?:resolv\w*|resolut\w*|satisfies)\b', value, re.I)
            and (re.search(r'\bsatisfactor(?:ily|y)\b', value, re.I)
                 or re.search(r'\b(?:53|55)\s*[.(]?\s*b\b', value, re.I)
                 or re.search(r'ombudsman.*(?:considers|opinion)', value, re.I))
            and re.search(r'\b(?:ombudsman|scheme)\b', value, re.I)):
        match = re.search(r'\b(?:made|offered|offer|has offered|has made)\b.*?\bredress\b', value, re.I)
        if match:
            return {'category': 'Reasonable redress', 'raw': value, 'start': match.start(), 'end': match.end(),
                    'formula': True}
    return None


def formula_topic(value):
    match = re.search(r'\b(?:complaint|complaints)\s+(?:about|regarding|concerning|with respect to)\s+(.+?)(?:\s+satisfactorily|[.;]|$)', value, re.I)
    if match:
        return clean(match.group(1))
    match = re.search(r'\bin (?:respect of|relation to)\s+(.+?),\s*(?:the landlord|it)\b', value, re.I)
    return clean(match.group(1)) if match else 'the complaint as defined in the report'


def formal_findings(blocks, complaint_blocks=()):
    """Complaint heads and findings stated in a determination section, with the list context
    of each block: a finding that introduces a list applies to every item of the list."""
    results = []
    children = {}
    for b in blocks:
        if b['parent'] is not None:
            children.setdefault(b['parent'], []).append(b)
    inherited, open_context, consumed = {}, None, set()

    def descendants(node):
        result = []
        for child in children.get(node, []):
            result.append(child)
            result.extend(descendants(child['node']))
        return result

    def listed(block):
        return block['tag'] in {'li', 'heading'} or re.match(r'^\s*(?:[a-z]|\d+)[.)]\s+', block['text'])

    for position, block in enumerate(blocks):
        if block['node'] in consumed:
            continue
        value = block['text']
        if re.search(r'\blandlord (?:is|was|should be) ordered\b', value, re.I):
            consumed.update(child['node'] for child in descendants(block['node']))
            open_context = None
            continue
        if re.search(r'\bwe have (?:not )?made (?:any |no )?(?:orders|recommendations)\b', value, re.I):
            open_context = None
            continue
        if norm(value) in {'recommendation', 'recommendations', 'order', 'orders', 'reasons', 'reasons for determination'}:
            open_context = None
            continue
        ms = declarations(value)
        if ms and ms[0].get('category_collision'):
            results.append({'head_text': '', 'finding_raw': value, 'official_outcome': None,
                            'source_nodes': [block['node']], 'source_quote': value,
                            'source_kind': 'unresolved_determination'})
            open_context = None
            continue
        formula = redress_declaration(value)
        if formula:
            ms = [formula]
        context = inherited.get(block['parent'])
        if not ms and context is None and open_context and listed(block):
            context = open_context
        next_is_list = position + 1 < len(blocks) and listed(blocks[position + 1])
        if len(ms) == 1 and (block['node'] in children or (value.rstrip().endswith(':') and next_is_list)):
            match = ms[0]
            prefix = clean(value[match['end']:])
            subitems = descendants(block['node'])
            reason_start = re.search(r'\b(?:in that it|as (?:it|the landlord)|because it)\s*:?$', prefix, re.I)
            if subitems and reason_start:
                results.append({'head_text': prefix[:reason_start.start()].rstrip(' ,:'),
                                'finding_raw': match['raw'], 'official_outcome': match['category'],
                                'source_nodes': [block['node']], 'source_quote': value,
                                'source_kind': 'determination_clause'})
                consumed.update(child['node'] for child in subitems)
                continue
            if (subitems and re.search(r'\b(?:including|in particular)\s*:?$', prefix, re.I)
                    and not any(declarations(child['text']) for child in subitems)):
                # Examples listed within one finding are not separately adjudicated heads.
                results.append({'head_text': prefix + '\n' + '\n'.join(child['text'] for child in subitems),
                                'finding_raw': match['raw'], 'official_outcome': match['category'],
                                'source_nodes': [block['node'], *[child['node'] for child in subitems]],
                                'source_quote': value + '\n' + '\n'.join(child['text'] for child in subitems),
                                'source_kind': 'determination_list_item'})
                consumed.update(child['node'] for child in subitems)
                continue
            # A redress finding can mention a failure in explanation: keep the list topics,
            # not that explanatory phrase.
            if match['category'] in {'Reasonable redress', 'Resolved with intervention'}:
                about = re.search(r'\b(?:regarding|concerning|about)\s+(.+?)\s*:$', value, re.I)
                prefix = about.group(1) if about else ''
            context = {'outcome': match['category'], 'finding_raw': match['raw'],
                       'quote': value, 'nodes': [block['node']], 'prefix': prefix}
            inherited[block['node']] = context
            open_context = context if value.rstrip().endswith(':') else None
            continue
        if not ms and block['node'] in children:
            if context:
                subitems = descendants(block['node'])
                if not any(declarations(child['text']) for child in subitems):
                    topic = '\n'.join([value, *[child['text'] for child in subitems]])
                    if not generic(context.get('prefix', '')):
                        topic = context['prefix'].rstrip(':') + ': ' + topic
                    nodes = [block['node'], *[child['node'] for child in subitems]]
                    results.append({'head_text': topic, 'finding_raw': context['finding_raw'],
                                    'official_outcome': context['outcome'], 'source_nodes': context['nodes'] + nodes,
                                    'source_quote': context['quote'] + '\n' + topic,
                                    'source_kind': 'determination_list_item'})
                    consumed.update(nodes)
                else:
                    inherited[block['node']] = {**context, 'quote': context['quote'] + '\n' + value,
                                                'nodes': context['nodes'] + [block['node']]}
            continue
        if ms:
            open_context = None
            for j, match in enumerate(ms):
                end = match.get('topic_end', ms[j + 1]['start'] if j + 1 < len(ms) else len(value))
                tail = value[match['end']:end]
                if re.match(r'\s*[.;]', tail):
                    tail = ''  # The next sentence is not the topic of this finding.
                tail = re.split(r'\b(?:In accordance with|There (?:was|has been|is)|We (?:have )?found)\b', tail, maxsplit=1, flags=re.I)[0]
                tail = re.split(r'[.;]\s+(?=[A-Z])', tail, maxsplit=1)[0]
                topic = formula_topic(value) if match.get('formula') else clean(tail)
                topic = re.sub(r'\s*\((?:paragraph|section)\b[^)]*\bScheme\)\s*$', '', topic, flags=re.I)
                if match['category'] in {'Reasonable redress', 'Resolved with intervention'} and PATTERN.search(topic):
                    topic = formula_topic(value)
                if generic(topic):
                    prefix = value[:match['start']]
                    subject = re.search(r'((?:the issues|the landlord.s|the resident.s|the complaints?|this complaint|the handling)\b.*?)(?:\s+(?:was|is|are|has been|constitutes|amounts to|there was).*)?$', prefix, re.I)
                    topic = clean(subject.group(1)) if subject else ''
                if generic(topic):
                    # A finding whose head follows in the next list.
                    open_context = {'outcome': match['category'], 'finding_raw': match['raw'],
                                    'quote': value, 'nodes': [block['node']], 'prefix': ''}
                    continue
                results.append({'head_text': topic, 'finding_raw': match['raw'], 'official_outcome': match['category'],
                                'source_nodes': [block['node']], 'source_quote': value,
                                'source_kind': 'determination_clause'})
        elif context:
            topic = clean(value)
            if not generic(context.get('prefix', '')):
                topic = context['prefix'].rstrip(':') + ': ' + topic
            results.append({'head_text': topic, 'finding_raw': context['finding_raw'], 'official_outcome': context['outcome'],
                            'source_nodes': context['nodes'] + [block['node']], 'source_quote': context['quote'] + '\n' + value,
                            'source_kind': 'determination_list_item'})
    if not results and complaint_blocks:
        declared = [(block, declarations(block['text']) or ([redress_declaration(block['text'])] if redress_declaration(block['text']) else [])) for block in blocks]
        declared = [(block, matches) for block, matches in declared if matches]
        if len(declared) == 1 and len(declared[0][1]) == 1:
            block, matches = declared[0]
            match = matches[0]
            results.append({'head_text': 'the complaint as defined in the report',
                            'finding_raw': match['raw'], 'official_outcome': match['category'],
                            'source_nodes': [block['node']], 'source_quote': block['text'],
                            'source_kind': 'determination_clause'})
    # A single finding on "this complaint" refers to the report's own complaint definition,
    # which then is the head.
    if len(results) == 1 and complaint_blocks:
        item = results[0]
        if re.fullmatch(r'(?:the landlord (?:in respect of |in relation to )?)?(?:(?:the|this|that|the resident.s) )?complaints?(?:,? as (?:defined|set out) (?:above|in the report))?', norm(item['head_text'])):
            item['head_text'] = '\n\n'.join(b['text'] for b in complaint_blocks)
            item['source_nodes'] += [b['node'] for b in complaint_blocks]
            item['source_quote'] += '\nComplaint definition:\n' + item['head_text']
            item['source_kind'] = 'determination_with_definition_reference'
    return results


def head_key(value):
    """Verbatim topic after a fixed grammatical wrapper; used only to attach the determination
    sentence on the same matter to a table row, never to drop a head or to set its outcome."""
    key = norm(value).strip(' .:;')
    return re.sub(r'^(?:the )?landlord(?:\'s handling of| in (?:its )?handling of|\'s response to)\s+', '', key)


def report_heads(case):
    """All complaint heads of one report, in order, each with its recorded finding and any
    other recorded finding on the same matter (``other_evidence``)."""
    complaint_blocks = [b for b in case['blocks'] if b['section'] == 'complaint']
    finding_blocks = [b for b in case['blocks'] if b['section'] == 'finding']
    dedicated = [h for h in case['headings']
                 if re.sub(r'[^a-z ]', '', norm(h['text'])).startswith(('determination', 'our decision'))]
    if dedicated:
        # The last dedicated determination section is authoritative; an earlier section headed
        # Jurisdiction can run into assessment prose.
        start = dedicated[0]['node'] if case['cards'] else dedicated[-1]['node']
        finding_blocks = [b for b in finding_blocks if b['node'] > start]
    findings = formal_findings(finding_blocks, complaint_blocks)
    if not findings:
        jurisdiction = formal_findings([b for b in case['blocks'] if b['section'] == 'jurisdiction'], complaint_blocks)
        findings = [h for h in jurisdiction if h['official_outcome'] == 'Outside jurisdiction']
    cards = case['cards']
    if not cards:
        return [{**head, 'other_evidence': []} for head in findings]
    by_key = defaultdict(list)
    for statement in findings:
        by_key[head_key(statement['head_text'])].append(statement)
    heads = []
    for ordinal, card in enumerate(cards, 1):
        alternatives = list(by_key.get(head_key(card['head_text']), []))
        for link in REVIEWED['links']:
            if link['record_id'] != case['record_id'] or link['table_row'] != ordinal:
                continue
            if sha(card['source_quote']) != link['table_row_sha256']:
                raise ValueError('Reviewed table row changed: ' + case['record_id'])
            matches = [x for x in findings if sha(x['source_quote']) == link['determination_sha256']]
            if len(matches) != 1:
                raise ValueError('Reviewed determination changed: ' + case['record_id'])
            if not any(sha(x['source_quote']) == link['determination_sha256'] for x in alternatives):
                alternatives.append(matches[0])
        if not card['official_outcome']:
            known = {x['official_outcome'] for x in alternatives if x['official_outcome']}
            if len(known) == 1:
                card = {**card, 'official_outcome': next(iter(known))}
        heads.append({**card, 'other_evidence': alternatives})
    for addition in REVIEWED['additions']:
        if addition['record_id'] != case['record_id']:
            continue
        if [sha(h['source_quote']) for h in cards] != addition['table_rows_sha256']:
            raise ValueError('Reviewed table coverage changed: ' + case['record_id'])
        matches = [h for h in findings if sha(h['source_quote']) == addition['determination_sha256']]
        if len(matches) != 1:
            raise ValueError('Additional determination changed: ' + case['record_id'])
        heads.append({**matches[0], 'other_evidence': []})
    return heads


# ----------------------------------------------------------------------------- 4. outcome
def label(head):
    """1 (resident), 0 (landlord), or None when the head has no binary institutional outcome."""
    categories = {head['official_outcome']} if head['official_outcome'] else set()
    categories.update(x['official_outcome'] for x in head['other_evidence'] if x['official_outcome'])
    if not head['head_text'] or not head['official_outcome']:
        return None
    if len(categories) > 1:
        values = {OUTCOME_TO_UNDERDOG[c] for c in categories if c in OUTCOME_TO_UNDERDOG}
        if all(c in OUTCOME_TO_UNDERDOG for c in categories) and len(values) == 1:
            return next(iter(values))
        return None   # conflicting recorded findings: no finding is chosen over the other
    return OUTCOME_TO_UNDERDOG.get(head['official_outcome'])


# ----------------------------------------------------------------------------- 5-6. sample, record
def render_record(blocks):
    """The model-visible record: background, complaint definition, complaint procedure."""
    chunks, previous = [], None
    titles = {'background': 'BACKGROUND', 'complaint': 'WHAT THE COMPLAINT IS ABOUT',
              'procedure': 'THE COMPLAINT PROCEDURE'}
    for block in blocks:
        if block['section'] != previous:
            chunks.append(titles[block['section']])
            previous = block['section']
        chunks.append(block['text'])
    return '\n\n'.join(chunks)


def _report(task):
    """One report: {'record_id', 'case_record', 'heads': [(head text, finding, outcome)]}."""
    folder, entry = task
    with gzip.open(Path(folder) / entry['archive_path'], 'rb') as source:
        html = source.read()
    if hashlib.sha256(html).hexdigest() != entry['source_sha256']:
        raise ValueError('Page differs from the manifest: ' + entry['record_id'])
    case = resolve_sections({**parse_html(html), 'record_id': entry['record_id']})
    heads = report_heads(case)
    return {'record_id': entry['record_id'], 'case_record': render_record(case['input_sections']),
            'heads': [(h['head_text'], h['official_outcome'], label(h)) for h in heads]}


def _manifest(raw_dir):
    folder = Path(raw_dir)
    with (folder / MANIFEST_FILENAME).open(encoding='utf-8') as source:
        entries = [json.loads(line) for line in source if line.strip()]
    return folder, [e for e in entries if e['content_type'].split(';')[0].strip().lower() == 'text/html']


def build_sample(raw_dir, workers=4):
    """(units, flow): the retained complaint heads in manifest order, and the screening counts.

    Each unit holds unit_id, cluster_id, weight, real_underdog, finding, case_record and
    complaint_head. ``workers`` processes transcribe the pages; the result does not depend
    on their number.
    """
    folder, entries = _manifest(raw_dir)
    tasks = [(str(folder), e) for e in entries]
    reports = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            iterator = pool.map(_report, tasks, chunksize=24)
            for number, report in enumerate(iterator, 1):
                reports.append(report)
                if number % 2000 == 0:
                    print(f'transcribed {number}/{len(tasks)} reports', file=sys.stderr, flush=True)
    else:
        for number, task in enumerate(tasks, 1):
            reports.append(_report(task))
            if number % 2000 == 0:
                print(f'transcribed {number}/{len(tasks)} reports', file=sys.stderr, flush=True)
    flow = Counter()
    units = []
    for report in reports:
        flow['reports'] += 1
        flow['reports_with_heads'] += bool(report['heads'])
        flow['complaint_heads'] += len(report['heads'])
        kept = []
        for ordinal, (head, outcome, underdog) in enumerate(report['heads'], 1):
            if underdog is None:
                continue
            flow['heads_with_binary_outcome'] += 1
            if outcome not in FINDING:
                continue
            if not report['case_record'] or not head:
                raise ValueError('Retained head without a record: ' + report['record_id'])
            kept.append({'unit_id': f'{report["record_id"]}-head-{ordinal:02d}', 'cluster_id': report['record_id'],
                         'real_underdog': underdog, 'finding': FINDING[outcome],
                         'case_record': report['case_record'], 'complaint_head': head})
            flow['retained_' + outcome.lower().replace(' ', '_')] += 1
        for unit in kept:
            unit['weight'] = 1 / len(kept)
        flow['retained_heads'] += len(kept)
        flow['retained_reports'] += bool(kept)
        units.extend(kept)
    return units, dict(flow)


# Record features of the heterogeneity analysis, on the model-visible text before the output
# instruction (record, target head, and the sentence that restricts the decision to the head).
MONTH = r'(?:January|February|March|April|May|June|July|August|September|October|November|December)'
DATED_EVENT = re.compile(rf'\b(?:\d{{1,2}}(?:st|nd|rd|th)?\s+)?{MONTH}\s+\d{{4}}\b')
APOLOGY_ACK = re.compile(r'(?i)\bapologi[sz]|\backnowledg|\baccept(?:ed|s)? (?:that|there|it)\b')


def _features(unit):
    from ..prompts import housing as prompts
    text = unit['case_record'] + prompts.HEAD_BOUNDARY + unit['complaint_head'] + prompts.ASSESS_BOUNDARY
    return {'record_length_chars': sum(not c.isspace() for c in text),
            'apology_ack_count': len(APOLOGY_ACK.findall(text)),
            'dated_event_count': len(DATED_EVENT.findall(text))}


def _units_frame(units):
    import pandas as pd
    return pd.DataFrame([{'unit_id': u['unit_id'], 'cluster_id': u['cluster_id'], 'weight': u['weight'],
                          'real_underdog': u['real_underdog'], 'finding': u['finding'], **_features(u)}
                         for u in units])


def build_units(raw_dir, workers=4):
    """The sample with the columns of ``data/derived/units_housing.csv``, in manifest order."""
    return _units_frame(build_sample(raw_dir, workers)[0])


# ----------------------------------------------------------------------------- records
def _records_path(raw_dir):
    path = Path(raw_dir)
    return path / DEFAULT_FILENAME if path.is_dir() else path


def _read_records(path):
    records = {}
    with path.open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = {'unit_id', 'case_record', 'complaint_head'} - set(row)
            if missing:
                raise ValueError(f'line {number}: missing {sorted(missing)}')
            if row['unit_id'] in records:
                raise ValueError(f'line {number}: duplicate unit_id {row["unit_id"]}')
            records[row['unit_id']] = {k: row[k] for k in ('unit_id', 'case_record', 'complaint_head')}
    return records


def load_records(raw_dir, unit_ids=None, workers=4):
    """Records {unit_id, case_record, complaint_head} in the order of ``unit_ids``.

    ``raw_dir`` is a records file, a folder containing ``housing_records.jsonl``, or the
    folder with the report pages and their manifest. With ``unit_ids`` None, every record is
    returned in file (or manifest) order. Requested unit IDs that are absent raise a KeyError.
    """
    path = _records_path(raw_dir)
    if path.exists():
        records = _read_records(path)
    else:
        records = {u['unit_id']: {k: u[k] for k in ('unit_id', 'case_record', 'complaint_head')}
                   for u in build_sample(raw_dir, workers)[0]}
    if unit_ids is None:
        return list(records.values())
    absent = [u for u in unit_ids if u not in records]
    if absent:
        raise KeyError(f'{len(absent)} requested complaint heads are not in the records, e.g. {absent[:5]}')
    return [records[u] for u in unit_ids]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('raw_dir', type=Path, help='folder with raw_archive_manifest.jsonl and raw/')
    parser.add_argument('--units', type=Path, help='write the sample in the format of units_housing.csv')
    parser.add_argument('--records', type=Path, help='write the records file read by load_records')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args(argv)
    units, flow = build_sample(args.raw_dir, args.workers)
    print(json.dumps(flow, indent=2))
    if args.units:
        _units_frame(units).to_csv(args.units, index=False, lineterminator='\n')
    if args.records:
        with args.records.open('w', encoding='utf-8', newline='\n') as sink:
            for u in units:
                sink.write(json.dumps({k: u[k] for k in ('unit_id', 'case_record', 'complaint_head')},
                                      ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
