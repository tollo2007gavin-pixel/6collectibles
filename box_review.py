"""Build the manual box editor from the same original corner sheets as pixel review."""
import base64
import hashlib
import html
import io
from pathlib import Path

from PIL import Image
from pixel_annotations import add_annotations


def write_review(batch, output):
    panels, results = [], []
    for card in batch['cards']:
        number = int(card['number'])
        heading = f'<section><h2>Card {number}</h2>'
        sheet = next((im for im in card['images'] if im['label'] == 'Corner close-ups'), None)
        if sheet is None:
            panels.append(heading + '<p>No back corner sheet available.</p></section>')
            continue
        uri = sheet['src']
        raw = base64.b64decode(uri.split(',', 1)[1], validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            width, height = image.size
        side = (width - 10) // 2
        if side < 32 or width != 2*side+10 or height != 2*side+50:
            panels.append(heading + '<p>Unsupported sheet layout.</p></section>')
            continue
        results.append(dict(number=number, listing=card['id'], analysis_mode='manual_boxes',
                            measurement_image_size=[width,height], source_sha256=hashlib.sha256(raw).hexdigest(),
                            candidates=[], excluded_candidates=[]))
        panels.append(heading + '<div class="comparison"><figure><img style="max-width:100%" src="' +
                      html.escape(uri,quote=True) + '" alt="Original saved corner sheet"></figure></div>' +
                      f'<label>Card notes <textarea id="pixel-note-{number}"></textarea></label></section>')
    page = ('<!doctype html><meta charset="utf-8"><title>Box review</title><h1>Card box review</h1>'
            '<div id="pixel-review-notes-controls"></div>' + ''.join(panels))
    page = add_annotations(page, results, batch, box_only=True)
    (output/'review.html').write_text(page, encoding='utf-8')
    return len(results)
