import argparse
import sys

from pii_redact import Redactor


def main():
    p = argparse.ArgumentParser(description="Mask personal data in text. Runs the 8-bit ONNX model unless --full is given.")
    p.add_argument("text", help="the text to mask, in quotes")
    p.add_argument("--full", action="store_true", help="use the full-precision model (needs: pip install torch transformers)")
    args = p.parse_args()

    kwargs = {}
    if args.full:
        try:
            from transformers.utils import logging
        except ImportError:
            sys.exit("--full needs PyTorch: pip install torch transformers")
        logging.disable_progress_bar()
        kwargs["backend"] = "torch"
    print(Redactor(**kwargs).redact(args.text)["redacted"])


if __name__ == "__main__":
    main()
