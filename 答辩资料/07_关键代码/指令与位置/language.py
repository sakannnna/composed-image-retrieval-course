"""Deterministic English edit parser. No image, file, query ID or label inputs.

Fields are hints, not a closed-world scene description. An empty target means
abstention, not a request to remove an attribute. The caller may fall back to
the original text score. A relation in a deleted noun phrase is not a goal.
"""
import re


# Short attribute vocabularies adapted from f200k/build.py, cirr/lexical.py
# and cir_pilot/scripts/top20.py. Word boundaries matter (e.g. "red" vs "tired").
FIELDS = {
    'color': 'colou?rs?|black|blue|gr[ae]y|white|green|brown|red|pink|purple|beige|orange|yellow|gold|silver|navy|burgundy|ivory|khaki|multicolou?r(?:ed)?|cream|teal|maroon|aqua|peach|dark(?:er)?|light(?:er)?|bright(?:er)?|lavender|coral|magenta|tan|turquoise',
    'material': 'fabric|materials?|denim|velvet|cotton|silk|crepe|wool|jersey|suede|linen|leather|satin|lace|stretch|polyester|knit|ponte|jacquard|corduroy|twill|cotton-blend|wool-blend|rubber|canvas',
    'pattern': 'stripe[ds]?|floral|solid|printed|pattern(?:ed)?|checked|plaid|plain|leopard|paisley|textured|embroidered|pinstripe|polka-dot|prints?|graphics?|logos?|designs?|lettering|writing',
    'length': 'long(?:er)?|short(?:er)?|length|sleeve(?:less|s|d)?|straps?|strapless|tank|halter|cami|cropped|capri',
    'cut': 'slim|flared|skinny|straight|tailored|tapered|wide-leg|straight-leg|slim-leg|bootcut|wide-legged|relaxed|fitted|slouchy|loose|pleated|baggy|high-rise|mid-rise|low-rise',
    'position': 'left|right|top|bottom|middle|cent(?:er|re)|above|below|under(?:neath)?|beside|behind|in front of|on top of|next to|location|position|spot',
    'count': r'\d+|one|two|three|four|five|six|seven|eight|nine|ten|single|pair|group|many|multiple|several|extra|fewer|number',
    'background': 'background|backdrop|setting|indoor[s]?|outdoor[s]?|inside|outside|sky|grass|field|forest|snow|beach|ocean|lake|river|park|street|road|room|kitchen',
    'view': 'angle|perspective|view|camera|zoom|close up|closeup|closer|farther|further|distance|aerial|profile|portrait',
    'action': r'sit(?:ting)?|stand(?:ing)?|run(?:ning)?|jump(?:ing)?|walk(?:ing)?|lying|hold(?:ing)?|eat(?:ing)?|play(?:ing)?|swim(?:ming)?|sleep(?:ing)?|looking|facing',
    'subject': 'subject|object|model|item|animal|dog|cat|person|man|woman|people',
    'brand': 'brand', 'type': 'shoe type', 'wearer': 'wearer',
}
PATTERNS = {k: re.compile(r'\b(?:' + s + r')\b') for k, s in FIELDS.items()}


def _fields(text):
    return [k for k, rx in PATTERNS.items() if rx.search(text)]


def _clean(s):
    return re.sub(r'^(?:a|an|the) +', '', s.strip(' .,;:!?'))


def _out(mode, pos='', neg='', keep=(), change=(), subject='', relation=''):
    change = list(dict.fromkeys(change))
    return dict(mode=mode, subject=subject, relation=relation, positive=_clean(pos),
                negative=_clean(neg), keep=[k for k in dict.fromkeys(keep) if k not in change],
                change=change)


# Relation and support noun must be attached to a desired placement phrase.
_PLACE = re.compile(
    r'\b((?:(?:to|on) (?:the )?)?(?:left|right) of|on top of|on|atop|underneath|under|below)'
    r' (?:the |an? )?(armchair|chair|table|couch|sofa|desk|bench|stool|shelf|bed|cabinet)\b'
)


def _scene(t):
    """Recover a placed object and its support, in either clause order."""
    if re.search(r"\b(?:without|not|never|remove|delete|don't|avoid|no)\b", t):
        return
    loc = _PLACE.search(t)
    relation = subject = old = goal = ''
    if loc:
        prep, anchor = loc.groups()
        relation = ('left_of' if 'left' in prep else 'right_of' if 'right' in prep
                    else 'under' if prep in ('under', 'underneath', 'below') else 'on')
        goal = loc.group()
        t = (t[:loc.start()].rstrip() + t[loc.end():]).strip()
        if re.fullmatch(r"(?:move|put|place|shift|relocate) (?:the )?(?:object|item|it)"
                        r"|keep .+? and (?:move|place|put|shift) it"
                        r"|i want the same (?:object|item),? this time"
                        r"|change the (?:object|item)'s (?:location|position) so that it is", t):
            return _out('scene', goal, keep=['subject', 'anchor'], change=['position'], relation=relation)
        # A selector before "with" refers to the old subject, not a move.
        if re.match(r'\s*(?:with|for|instead of)\b', loc.string[loc.end():]):
            return
    preserved = bool(re.search(r'\b(?:same (?:spot|location|position|place)|(?:location|position|spot) (?:unchanged|the same)|keeping (?:its|the) (?:position|location)|in (?:the )?same place)\b', t))
    m = re.fullmatch(r'(?:replace|swap|exchange) (.+?) (?:with|for) (.+?)(?:,? (?:and (?:put|place|move|set) it|keeping .+|without moving it))?', t)
    if m:
        old, subject = m.groups()
        # A bare definite object exchange conventionally leaves its location
        # alone. Avoid treating attribute swaps or directional selectors this way.
        if not (loc or preserved):
            if not (old.startswith('the ') and subject.startswith('the ')):
                return
            if re.search(r'\b(?:left|right|top|bottom|smaller|larger|one|that|which|color|background|sleeves?)\b', t):
                return
            if set(_fields(old)) & set(_fields(subject)) & {'color', 'material', 'pattern', 'length', 'cut'}:
                return
    elif (m := re.fullmatch(r'(?:show|use|place) (.+?) in place of (.+?)(?:\. leave .+)?', t)):
        subject, old = m.groups()
    elif (m := re.fullmatch(r'(?:.+? (?:and |\. )?)?use (.+?) (?:instead of|rather than) (.+)', t)) and (loc or preserved):
        subject, old = m.groups()
    elif loc and (m := re.fullmatch(r'(?:in place of|instead of) (.+?),? (?:show|use|place|put) (.+?)(?: sitting| resting)?', t)):
        old, subject = m.groups()
    elif loc and (m := re.fullmatch(r'(?:find|show|put|place) (?:me )?((?:the |an? ).+?)(?: sitting| resting)?', t)):
        subject = m.group(1)
    else:
        return
    subject = _clean(subject)
    if len(subject.split()) > 6 or re.search(r'[.,;]|\b(?:and|but|instead|with|without)\b', subject):
        return
    return _out('scene', (subject + ' ' + goal).strip(), old,
                ['anchor'] if relation else ['anchor', 'position'],
                ['subject', 'position'] if relation else ['subject'], subject, relation)


_DEL = r"(?:remove|withdraw|clear|detach|discard|eliminate|erase|get rid of|delete|omit|extract|exclude|take away|take out|without|no longer|no|not)"
_ADD = r"(?:append|attach|add|with|supplement|embed|incorporate|put|include|enclose|insert)"


def parse(text):
    """Return explicit edit phrases and field hints from one English string."""
    t = ' '.join(text.lower().replace('’', "'").split()).strip(' .!?')
    t = re.sub(r'^(?:please |could you |can you )+', '', t)
    if not t or re.search(r"\b(?:do not|don't|never|avoid|not only)\b", t):
        return _out('free')
    scene = _scene(t)
    if scene:
        return scene
    # Keep decimal points inside measurements.
    t, *tail = re.split(r'[.,;]? (?:but )?(?:keep|keeping|retain|retaining) ', t, maxsplit=1)
    keep = _fields(' '.join(tail))
    m = re.fullmatch(r'(?:change|switch|alter) (?:the )?(.+?) from (.+?) to (.+)', t)
    if m:
        field, old, new = m.groups()
        suffix = {'toe style': ' shoes', 'heel height': ' heels'}.get(field, ' ' + field)
        return _out('swap', new + suffix, old + suffix, keep, [field.replace(' ', '_')])
    m = re.fullmatch(r'(?:find|show) the same (?:shoe )?model in (.+?) instead of (.+?)(?:\. the colou?r may (?:differ|change))?', t)
    if m:
        return _out('swap', m[1] + ' shoes', m[2] + ' shoes', ['subject'], ['material'])
    m = re.fullmatch(r'make it ([\w-]+) instead of ([\w-]+)', t)
    if m:
        fields = _fields(m[1]) or ['state']
        return _out('swap', m[1], m[2], ['subject'], fields)
    # Remove the entire description, including conjunctions and relative
    # clauses, unless another explicit instruction starts.
    if (m := re.fullmatch(_DEL + r' (.+)', t)) and not re.search(
            r'(?:\b(?:and|but) |[,;.]\s*)(?:then )?(?:add|put|show|keep|use|make|include|place|replace|change|move|turn|find|display)\b', t):
        return _out('remove', '', m[1], keep, _fields(m[1]) or ['subject'])
    if not re.search(r'\b(?:no|not|without|remove|delete)\b', t):
        m = re.fullmatch(r'(?:replace|repalce|displace|overwrite|interchange|exchange|swap|substitute|change|turn|make|adjust|modify|reassign|alternate|switch) (.+) (?:with|for|into|to) (.+)', t)
        if m:
            old, new = m.groups()
        elif (m := re.fullmatch(r'(?:use |show |find |make it )?(.+?) (?:instead of|rather than) (.+)', t)):
            new, old = m.groups()
        elif (m := re.fullmatch(r'(?:instead of|in place of) (.+?), (?:show |use )?(.+)', t)):
            old, new = m.groups()
        else:
            new = old = ''
        if new:
            fields = _fields(new) or ['subject']
            if 'subject' not in fields and len(new.split()) <= 2:
                keep.append('subject')
            return _out('swap', new, old, keep, fields)
    pos, neg, changes = [], [], []
    addition = False
    for part in re.split(r'[,;.!?]+\s*|\s+(?:but|and then|and)\s+|\s+(?=(?:without|not|no)\b)', t):
        part = part.strip()
        if not part:
            continue
        if re.match(r'^(?:keep|same|retain|leave|unchanged|the same)\b', part):
            keep.extend(_fields(part))
            continue
        if m := re.fullmatch(_DEL + r' (.+)', part):
            neg.append(m[1])
            changes.extend(_fields(m[1]) or ['subject'])
            continue
        if m := re.fullmatch(_ADD + r' (.+)', part):
            part, addition = m[1], True
        part = re.sub(r'^(?:find|show|use|make|give me|i want|is|has) (?:it |me )?', '', part)
        if part in ('is', 'has', 'does', 'do', 'with', 'and', 'it', 'there is', 'there are'):
            continue
        if part:
            pos.append(part)
            changes.extend(_fields(part))
    mode = 'swap' if neg and pos else 'remove' if neg else 'add' if addition else 'free'
    return _out(mode, ', '.join(pos), ', '.join(neg), keep, changes or (['subject'] if addition else []))
