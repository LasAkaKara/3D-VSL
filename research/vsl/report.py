"""Tables and result files for the notebooks."""
import json

from .paths import RESULTS


def pct(x, digits=2):
    return '–' if x is None else f'{100 * x:.{digits}f}'


def table(headers, rows):
    """Markdown table (rendered in notebooks)."""
    from IPython.display import Markdown
    lines = ['| ' + ' | '.join(headers) + ' |', '|' + '---|' * len(headers)]
    lines += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return Markdown('\n'.join(lines))


def save_result(name, value):
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f'{name}.json').write_text(json.dumps(value, indent=1, ensure_ascii=False, default=float))
    return value


def load_result(name):
    path = RESULTS / f'{name}.json'
    return json.loads(path.read_text()) if path.exists() else None


def cached(name, compute, recompute=False):
    """Load results/<name>.json, or compute and save it."""
    value = None if recompute else load_result(name)
    return save_result(name, compute()) if value is None else value
