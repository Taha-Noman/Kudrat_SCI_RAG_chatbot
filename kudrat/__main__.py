"""Run python -m kudrat build or python -m kudrat chat [--inspect]."""
import argparse
import json


def main():
    parser = argparse.ArgumentParser(description='Kudrat knowledge companion')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('build', help='translate and index prepared passages')
    chat = commands.add_parser('chat', help='start an in-memory conversation')
    chat.add_argument('--inspect', action='store_true', help='show query and passage IDs')
    args = parser.parse_args()
    from .models import Models
    from .pipeline import ask, build, load_index
    if args.command == 'build':
        print(f'Indexed {build(Models())} passages.')
        return
    index = load_index()
    models = Models(chat=True)
    history = []
    while True:
        try:
            question = input('You (/quit to exit)> ').strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question == '/quit':
            break
        if not question:
            continue
        try:
            answer, references, trace = ask(models, index, question, history, track_history=True)
        except (ValueError, KeyError, TypeError) as exc:
            print(f'Could not produce a checked response ({exc}). Please rephrase.')
            continue
        print(answer)
        for label, ref in references.items():
            source = ref['title']
            date = ref['publication_date'] or 'publication date unavailable'
            pages = ', '.join(str(page) for page in ref['pages'])
            location = f'pages {pages}' if pages else ref['section']
            print(f"[{label}] {source} | {date} | {location} | {ref['url']}")
        if args.inspect:
            print(json.dumps(trace, ensure_ascii=False))
        if trace['retain_turn']:
            history = (history + [dict(question=question, answer=answer)])[-3:]


if __name__ == '__main__':
    main()
