"""Extract wiki tables for review without assigning unsupported version facts."""
import hashlib
from bs4 import BeautifulSoup


KEYWORDS = ('pokémon', 'pokemon', 'trainer', 'wild', 'encounter', 'item', 'move', 'party')


def extract_tables(html, source_url, part, revision, source_sha256):
    soup = BeautifulSoup(html, 'html.parser')
    content = soup.select_one('.mw-parser-output')
    if content is None:
        raise ValueError('Article content not found')
    results = []
    for table in content.find_all('table'):
        if table.find_parent('table') is not None:
            continue
        classes = {c.casefold() for c in table.get('class', [])}
        if classes & {'navbox', 'infobox', 'toc'}:
            continue
        prev = table.find_previous(['h2', 'h3', 'h4'])
        heading = prev.get_text(' ', strip=True) if prev else 'Introduction'
        caption_node = table.find('caption', recursive=False)
        caption = caption_node.get_text(' ', strip=True) if caption_node else ''
        rows = []
        for tr in table.find_all('tr'):
            if tr.find_parent('table') is not table:
                continue
            cells = []
            for cell in tr.find_all(['th', 'td'], recursive=False):
                cells.append({'text': cell.get_text(' ', strip=True), 'header': cell.name == 'th',
                              'rowspan': int(cell.get('rowspan', 1)), 'colspan': int(cell.get('colspan', 1))})
            if cells:
                rows.append(cells)
        if not rows:
            continue
        sample = ' '.join([heading, caption] + [c['text'] for row in rows[:3] for c in row]).casefold()
        if not any(term in sample for term in KEYWORDS):
            continue
        fingerprint = hashlib.sha256((source_url + '\0' + heading + '\0' + str(table)).encode()).hexdigest()[:20]
        results.append({'id': 'table:' + fingerprint, 'source': source_url, 'source_revision': revision,
                        'source_sha256': source_sha256, 'part': part, 'heading': heading, 'caption': caption,
                        'rows': rows, 'version': 'unverified', 'status': 'needs_manual_version_and_semantics_review'})
    return results
