"""Hand-written regression cases, independent of gallery metadata and scores.

These examples exercise the grammar; they do not measure open-text accuracy.
Known limits include nested negation, prepositional attachment, ellipsis,
mixed requests and duplicate or conflicting descriptions. A definite exchange
implicitly keeps position. It need not do so in every real-world photograph.
"""
from language import parse


def check():
    cases = [
        ("Please exchange the violin for the saxophone.",
         dict(mode='scene', subject='saxophone', relation='', negative='violin', keep=['anchor', 'position'])),
        ("Could you relocate the item underneath the desk?",
         dict(mode='scene', subject='', relation='under', keep=['subject', 'anchor'])),
        ("In place of the kettle, show the bowl of fruit resting on top of the bench.",
         dict(mode='scene', subject='bowl of fruit', relation='on', negative='kettle')),
        ("Place the item on the left of the shelf. Use the vase rather than the lantern.",
         dict(mode='scene', subject='vase', relation='left_of', negative='lantern')),
        ("Keep the guitar and place it right of the couch.",
         dict(mode='scene', subject='', relation='right_of', keep=['subject', 'anchor'])),
        ("Replace the violin with the viola and set it below a stool.",
         dict(mode='scene', subject='viola', relation='under', change=['subject', 'position'])),
        ("Show a wind-up toy sitting atop the cabinet.",
         dict(mode='scene', subject='wind-up toy', relation='on')),
        ("Replace the vase on the desk with a flower pot.",
         dict(mode='swap', positive='flower pot', negative='vase on the desk', relation='')),
        ("Delete the left bird that is tall and white.",
         dict(mode='remove', negative='left bird that is tall and white', positive='', relation='')),
        ("Remove the dog under the chair and add a tiger.",
         dict(mode='swap', positive='tiger', negative='dog under the chair', relation='')),
        ("Remove the brown bear, then add a green frog.",
         dict(mode='swap', negative='brown bear', relation='')),
        ("Replace purple with ivory", dict(mode='swap', positive='ivory', negative='purple', change=['color'])),
        ("Replace the animal with stripes with a zebra.",
         dict(mode='swap', positive='zebra', negative='animal with stripes')),
        ("Switch the heel height from 3.25 inches to 2 inches. Keep the same brand and color.",
         dict(mode='swap', positive='2 inches heels', negative='3.25 inches heels', change=['heel_height'])),
        ("Find the same shoe model in canvas instead of felt. The color may change.",
         dict(mode='swap', positive='canvas shoes', negative='felt shoes', keep=['subject'], change=['material'])),
        ("Make it polished instead of rusty.",
         dict(mode='swap', positive='polished', negative='rusty', keep=['subject'], change=['state'])),
        ("A green dress without stripes", dict(positive='green dress', negative='stripes')),
        ("Keep the color but add longer sleeves.", dict(keep=['color'], change=['length'])),
        ("Please do not move the object under the table.",
         dict(mode='free', positive='', negative='', change=[])),
        ("", dict(mode='free', positive='', negative='', keep=[], change=[])),
    ]
    for text, expected in cases:
        result = parse(text)
        assert set(result) == {'mode', 'subject', 'relation', 'positive', 'negative', 'keep', 'change'}
        assert not set(result['keep']) & set(result['change'])
        assert result['relation'] in ('', 'left_of', 'right_of', 'on', 'under')
        assert all(result[key] == value for key, value in expected.items()), (text, expected, result)
    print(f'{len(cases)} hand-written English edit checks passed')


if __name__ == '__main__':
    check()
