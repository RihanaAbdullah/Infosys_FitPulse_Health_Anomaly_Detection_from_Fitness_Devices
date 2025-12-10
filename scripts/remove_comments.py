import io
import sys
import tokenize


def strip_comments(src: str) -> str:
    """Return source with Python COMMENT tokens removed, preserving strings and formatting."""
    out_tokens = []
    try:
        gen = tokenize.generate_tokens(io.StringIO(src).readline)
    except Exception:
        return src

    for toknum, tokval, start, end, line in gen:
        if toknum == tokenize.COMMENT:
            continue
        out_tokens.append((toknum, tokval))

    try:
        return tokenize.untokenize(out_tokens)
    except Exception:
        return src


def process_file(path: str) -> str:
    with open(path, 'r', encoding='utf-8') as f:
        src = f.read()
    cleaned = strip_comments(src)
    out_path = path + '.cleaned'
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(cleaned)
    return out_path


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python remove_comments.py <file1.py> [file2.py ...]')
        sys.exit(1)

    paths = sys.argv[1:]
    for p in paths:
        try:
            out = process_file(p)
            print(f'Cleaned: {p} -> {out}')
        except Exception as e:
            print(f'Error processing {p}: {e}')
