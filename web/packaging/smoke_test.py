"""Exercise an already-running packaged website and deck using real inference."""
import argparse
import json
from pathlib import Path
import tempfile
import zipfile

from playwright.sync_api import sync_playwright, expect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--web-url', default='http://127.0.0.1:8875')
    parser.add_argument('--pitch-url', default='http://127.0.0.1:8876')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {'page_errors': [], 'failed_assets': [], 'external_requests': []}
    with tempfile.TemporaryDirectory(prefix='vsl-package-query-') as temporary:
        clip = Path(temporary) / 'example.mp4'
        with zipfile.ZipFile(args.root / 'research/data/VSL400/Part_1(1).zip') as archive:
            clip.write_bytes(archive.read(sorted(archive.namelist())[0]))
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            context = browser.new_context(viewport={'width': 1440, 'height': 1000})
            def route(request):
                if request.request.url.startswith(('http://127.0.0.1:', 'data:', 'blob:')):
                    request.continue_()
                else:
                    summary['external_requests'].append(request.request.url)
                    request.abort()
            context.route('**/*', route)
            page = context.new_page()
            page.on('pageerror', lambda error: summary['page_errors'].append(str(error)))
            page.on('response', lambda response: summary['failed_assets'].append(response.url)
                    if response.status >= 400 else None)
            page.goto(args.web_url)
            page.wait_for_load_state('networkidle')
            expect(page.locator('#connection')).to_contain_text('400 words', timeout=30000)
            health = page.request.get(args.web_url + '/api/health').json()
            assert health['translation']['configured'], health
            summary['health'] = health
            summary['catalog_words'] = len(page.request.get(args.web_url + '/api/follow-signs').json()['signs'])
            assert summary['catalog_words'] == 400
            for backend in ('projected', 'native'):
                page.goto(args.web_url)
                page.wait_for_load_state('networkidle')
                expect(page.locator('#uploadButton')).to_be_enabled()
                page.locator('#matchingLibrary').select_option(backend)
                page.locator('#fileInput').set_input_files(str(clip))
                expect(page.locator('.candidate')).to_have_count(5, timeout=180000)
                query_id = page.evaluate('comparison.id')
                labels = page.locator('.candidate-word').all_text_contents()
                assert len(set(labels)) == 5, labels
                result = page.request.get(args.web_url + '/api/queries/' + query_id).json()
                assert result['result']['backend'] == backend, result
                reference = page.request.get(args.web_url + '/api/queries/' + query_id + '/reference?rank=1')
                assert reference.ok, reference.text()
                assert reference.json()['kp']
                summary[backend] = {'labels': labels, 'reference_take': reference.json()['template_take']}
                page.screenshot(path=str(args.output / (backend + '.png')), full_page=True)
                expect(page.locator('#uploadButton')).to_be_enabled()
            page.locator('#followButton').click()
            page.wait_for_function("document.querySelector('#followVideo').readyState >= 2", timeout=30000)
            assert page.locator('#followVideo').evaluate('(video) => video.duration > 0')
            summary['reference_video_playback'] = True
            page.locator('#followClose').click()
            page.locator('#clearWords').click()
            for word in ('Tôi', 'ăn', 'cơm'):
                page.locator('#customWord').fill(word)
                page.locator('#wordForm button').click()
            page.locator('#translateButton').click()
            expect(page.locator('#translatedSentence')).not_to_be_empty(timeout=90000)
            summary['sentence'] = page.locator('#translatedSentence').inner_text()
            page.goto(args.web_url + '/capture-room')
            page.wait_for_load_state('networkidle')
            assert '3-camera' in page.content() or 'Three-camera' in page.content()
            summary['capture_room_page'] = True

            page.set_viewport_size({'width': 1920, 'height': 1080})
            page.goto(args.pitch_url)
            page.wait_for_load_state('networkidle')
            page.evaluate('document.fonts.ready')
            assert page.evaluate('document.fonts.check(\'700 20px "Be Vietnam Pro"\')')
            slides = page.locator('.slide').count()
            assert slides >= 12, slides
            for index in range(slides):
                page.evaluate('(index) => show(index)', index)
                page.wait_for_function("Array.from(document.querySelectorAll('.slide.active img')).every(image => image.complete && image.naturalWidth > 0)")
                videos = page.locator('.slide.active video')
                for number in range(videos.count()):
                    videos.nth(number).evaluate('(video) => video.load()')
                    expect(videos.nth(number)).to_have_js_property('readyState', 4, timeout=30000)
                page.screenshot(path=str(args.output / f'slide-{index+1:02d}.png'))
            summary['pitch_slides'] = slides
            assert not summary['page_errors'], summary['page_errors']
            assert not summary['failed_assets'], summary['failed_assets']
            assert not summary['external_requests'], summary['external_requests']
            browser.close()
    (args.output / 'validation.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({'passed': True, 'slides': slides, 'catalog_words': 400,
                      'backends': ['projected', 'native'], 'sentence': summary['sentence']}))


if __name__ == '__main__':
    main()
