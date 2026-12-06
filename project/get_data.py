import argparse
from pathlib import Path
import subprocess

SOURCE = 'https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small'
EXPECTED = {
    'ETTh1.csv': 'f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066',
    'ETTh2.csv': 'a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b',
}


def main():
    from hashlib import sha256

    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'dataset')
    folder = parser.parse_args().output
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in EXPECTED.items():
        path = folder / name
        if path.is_file() and sha256(path.read_bytes()).hexdigest() == expected:
            print(f'{name} {expected}')
            continue
        tmp = path.with_suffix('.download')
        subprocess.run(['curl', '-fLsS', f'{SOURCE}/{name}', '-o', str(tmp)], check=True)
        actual = sha256(tmp.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f'{name} SHA-256 mismatch: {actual}')
        tmp.replace(path)
        print(f'{name} {actual}')


if __name__ == '__main__':
    main()
