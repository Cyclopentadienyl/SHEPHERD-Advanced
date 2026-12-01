"""
The one rule for a value read from a file that an answer carries
================================================================
Review fix RC-R1 wrote it in `src.utils.checkpoint_paths`, beside the
checkpoint readers that first needed it; that module re-exports these names,
and every reader above it reads by them. **It lives here, at the lowest layer
that reads such a file** (review fix R12S-2, 2026-12-01): the saved settings
file (`src.config.deployment_settings`) is read in `src.config`, which may
import nothing above it (`.import-linter.ini`), and a source URL in it holding
a lone surrogate was read as fine and made the Sources view's whole answer
fail. One rule, one place: the code was moved unchanged.

**The strict parse of a small JSON record** (`strict_json`, 2026-12-01, the
package format, `docs/working/packages/SPEC.md` A.4): strict UTF-8, a key
stated twice refused as a `DuplicateKey` (with `refuse_duplicate_keys`' words,
that function moved here unchanged from `src.evaluation.cohort_registry`,
which reads its case sources with it), no NaN or Infinity, no whole number
too long to read, nesting too deep for the parser refused rather than raised,
and then this rule within the record format's own bounds. Used by the package
jobs' record readers (`src.kg.package_format`), which sit below the registry
and may not import it.

Module: src/config/plain_data.py
"""
from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

__all__ = ["PLAIN_DEPTH", "PLAIN_VALUES", "DuplicateKey", "NotPlainData", "plain_data",
           "plain_data_problem", "refuse_duplicate_keys", "strict_json", "text_problem"]

#: **The bounds of a reader whose loader shares parts** (`plain_data`'s `depth`
#: and `values`): how deep a value may nest, and how many values the walk may
#: read in all, one held many times over counting each time. Past either, the
#: value is refused naming where the walk stopped, so the walk is bounded however
#: the file was written. A checkpoint's safe loader reads any depth and shares
#: values freely, and so do YAML's anchors and aliases: one list held many times
#: over at each level is a few objects in the file (a few lines of YAML) and more
#: values than any walk can read. The deepest part a model record compares, a
#: graph view rule, is a mapping holding a list of names; the YAML's taken
#: values are a mapping of lists of addresses. Defined in
#: `src.utils.checkpoint_paths` (review fix RC-R1) and moved here with the rule
#: (review fix R12S-R3-N1, 2026-12-01), so the legacy YAML's reader
#: (`src.ontology.settings`) passes the same bounds as the checkpoint readers
#: (the model record's, `src.models.bundle.record`; the listing's training
#: settings, `run_plan.recorded_training_settings`). A value parsed from JSON,
#: which cannot share a part, is never held to them (review fix RC-R1).
PLAIN_DEPTH = 16
PLAIN_VALUES = 10_000


def text_problem(value: Any) -> Optional[str]:
    """**The one check of a string read from a checkpoint before an answer
    shows it**, the record reader's (`src.models.bundle.record`), the
    listing's (`_read_one`) and the training status's: why `value` is not
    text, as the words a reason goes on from, or None for a string every
    character of which encodes as UTF-8. The safe loader reads any string a
    pickle holds, a lone surrogate ("\\udc80") among them, which no answer
    can encode: one file holding one in a field a list shows made that whole
    list answer HTTP 500. The caller names the field; the value itself is
    never echoed."""
    if not isinstance(value, str):
        return f"is a {type(value).__name__}, not text"
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        return f"is not text: character {exc.start} is a lone surrogate"
    return None


class NotPlainData(ValueError):
    """Why a value is not plain data an answer can carry (`plain_data`):
    `steps`, the path from the value's root to the part refused (a mapping's
    keys and a list's indices), `where`, that path as words (`name`, then
    ``.key`` and ``[index]``), and `why`, the words a reason goes on from.
    Never the value itself."""

    def __init__(self, name: str, steps: Tuple[Union[str, int], ...], why: str) -> None:
        self.name, self.steps, self.why = name, tuple(steps), why
        where = self.where
        super().__init__(f"{where} {why}" if where else why)

    @property
    def where(self) -> str:
        text = self.name
        for step in self.steps:
            text += f"[{step}]" if isinstance(step, int) else (f".{step}" if text else step)
        return text


def plain_data(value: Any, name: str = "", *, depth: Optional[int] = None,
               values: Optional[int] = None, finite: bool = True) -> Any:
    """**The one rule for a value read from a file that an answer must carry**
    (review fix RC-R1): `value` (named `name`) as plain data that states its
    kind beside its content, or a `NotPlainData` naming the path to the first
    part that is not, and why, never the value.

    Plain data is what every answer can carry and compare: null, a boolean, a
    finite number, a string that is text (`text_problem`: a lone surrogate is
    not, and no answer can encode one; valid Unicode of every script is), a
    list (or tuple), and a mapping keyed by such strings. Anything else, a
    number that is not finite among it (no JSON answer holds one), is refused.
    Two values are the same exactly when their returned forms are: by kind as
    well as content, so a boolean is never a number (Python's ``True == 1``),
    and a value with no one answer to ``==`` (a tensor the safe loader also
    accepts) is refused, never compared.

    **The walk ends for every value it is given, at any depth** (the
    reviewer's K8-4r2 recheck: a list holding itself made a recursive walk run
    until `RecursionError`). It keeps its own path, never the interpreter's
    stack, so a value nested deeper than the interpreter can recurse (JSON
    parses one thousands of levels deep) is read to its end or refused, never
    a `RecursionError`. A scalar is judged where it stands; a list or mapping
    already on the path walked (a value holding itself) is refused, for every
    value. **Bounds only where the safe loader reads**: `depth` (how many lists
    and mappings may lie above a part) and `values` (how many values the walk
    may read in all, one held many times over counting each time) refuse what
    lies past them, naming where the walk stopped. A reader whose loader shares
    parts passes them (`PLAIN_DEPTH`, `PLAIN_VALUES`: the safe loader and YAML's
    aliases read any depth and share values freely, so a few objects in a file
    can be more values than any walk can read): the model record's
    (`src.models.bundle.record`), the listing's training settings
    (`run_plan.recorded_training_settings`) and, since review fix R12S-R3-N1
    (2026-12-01), the legacy YAML's (`src.ontology.settings`, whose unbounded
    walk read a nine-line file of nested aliases for minutes). A value parsed from JSON (a
    report, a ledger record, a manifest) is read with none, the default
    (review fix RC-R1, the reviewer's case: a record holding 10,001 legitimate
    build facts): it cannot hold itself or share a part, so the walk is as
    long as the file; where what a reader shows of it must be bounded, its
    format's own bound does it (a record's components by a report's
    `MAX_REPORT_DEPTH`, `src.api.services.record_views`; a collected
    component by the depth its report can hold, `run_environment`; since
    2026-12-01 a package's record and an import's record by their format's
    depth and count, which `strict_json` passes here).
    ``finite=False`` only where the reader itself gives each number that is
    not finite a form every answer carries before any answer gets it (a
    checkpoint's training settings, which may record one, are shown with it as
    its text: `run_plan.recorded_training_settings`); every other part is
    judged as above.

    Every reader that shows what a file holds reads it by this rule: a model
    record's compared and shown parts (`src.models.bundle.record`), a
    component's facts when collected and when read
    (`src.utils.run_environment.component_facts`, the record views), each
    record view and measurement setting (`src.api.services.record_views`), a
    checkpoint's training settings (`run_plan.recorded_training_settings`),
    each row of the results service (`src.api.services.results`) and, since
    review fix DS-R1 (2026-12-01), a stored source file's receipt
    (`src.kg.source_store.read_receipt`) and a data job's record and progress
    file (`training_manager._read_record`, `job_progress.read_progress`);
    since the review of that fix (R12S-1, R12S-2, 2026-12-01), a workspace's
    dataset record (`src.kg.provenance.validate_record`, which its writer
    applies too) and the saved settings file
    (`src.config.deployment_settings.parse`); since its recheck (R12S-R1,
    R12S-R2), what the legacy YAML gives (`src.ontology.settings.
    load_ontology_settings`, within `PLAIN_DEPTH` and `PLAIN_VALUES` since
    R12S-R3-N1) and a workspace's build record (`src.kg.artifacts.
    _build_record_problems`, its writer's rule too); and since the third recheck
    (R12S-R3-N2, 2026-12-01), a workspace's split manifest
    (`src.kg.artifacts.read_split_manifest`, which `generate_training_samples`
    applies before writing) and a cohort version's manifest
    (`src.evaluation.cohort_registry.resolve_version`). **Each reader applies
    it first, over the whole file**, so a refusal names the place whatever the
    reader shows; `tests/unit/test_answers_hold_plain_data.py` plants a lone
    surrogate in every string and key of every file the Datasets answer and
    GET /workspaces parse, so a new reader there is held to it the day it
    parses its file."""
    root, opened_now = object(), object()
    walked = 0
    # The lists and mappings open on the path walked, outermost first, each as
    # [itself, the step it was reached by, its parts not yet read, the forms of
    # those read], and their ids, which find a value holding itself.
    opened: List[List[Any]] = []
    on_path: set = set()

    def where(step: Any) -> Tuple[Union[str, int], ...]:
        steps = tuple(frame[1] for frame in opened[1:])
        return steps if step is root else steps + (step,)

    def read(part: Any, step: Any) -> Any:
        """`part`'s form when it is a scalar; `opened_now` once a list or a
        mapping is opened for its parts to be read; or its refusal."""
        nonlocal walked
        walked += 1
        if values is not None and walked > values:
            raise NotPlainData(name, (), f"holds more than {values} values")
        if part is None:
            return ("null",)
        if isinstance(part, bool):
            return ("boolean", part)
        if isinstance(part, (int, float)):
            if finite and isinstance(part, float) and not math.isfinite(part):
                raise NotPlainData(name, where(step), "is not a finite number")
            return ("number", part)
        if isinstance(part, str):
            why = text_problem(part)
            if why is not None:
                raise NotPlainData(name, where(step), why)
            return ("string", part)
        if not isinstance(part, (list, tuple, Mapping)):
            raise NotPlainData(name, where(step), f"is a {type(part).__name__}, not plain data")
        if id(part) in on_path:
            raise NotPlainData(name, where(step),
                               f"is a {type(part).__name__} that contains itself")
        if depth is not None and len(opened) >= depth:
            raise NotPlainData(name, where(step), f"nests deeper than {depth} levels")
        if isinstance(part, Mapping):
            for key in part:
                if not isinstance(key, str):
                    raise NotPlainData(name, where(step), f"has a key that is not a string "
                                                          f"({type(key).__name__})")
                why = text_problem(key)
                if why is not None:
                    raise NotPlainData(name, where(step), f"has a key that {why}")
            opened.append([part, step, iter(part.items()), {}])
        else:
            opened.append([part, step, iter(enumerate(part)), []])
        on_path.add(id(part))
        return opened_now

    def keep(forms: Any, step: Any, form: Any) -> None:
        if isinstance(forms, dict):
            forms[step] = form
        else:
            forms.append(form)

    form = read(value, root)
    while opened:
        part, step, parts, forms = opened[-1]
        for inner, child in parts:
            read_form = read(child, inner)
            if read_form is opened_now:
                break  # its parts are read first, then this one's others
            keep(forms, inner, read_form)
        else:
            opened.pop()
            on_path.discard(id(part))
            form = ("mapping", forms) if isinstance(forms, dict) else ("list", tuple(forms))
            if opened:
                keep(opened[-1][3], step, form)
    return form


def plain_data_problem(value: Any, name: str = "", **bounds: Any
                       ) -> Optional[NotPlainData]:
    """Why `value` is not plain data an answer can carry (`plain_data`, its
    `bounds` and ``finite`` as there), or None: for a reader that only asks."""
    try:
        plain_data(value, name, **bounds)
    except NotPlainData as exc:
        return exc
    return None


def refuse_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    """`json` keeps the last of two equal keys silently; a case stating its
    disease twice is ambiguous, so it is refused instead.

    *Moved unchanged from `src.evaluation.cohort_registry` (2026-12-01), which
    reads its case sources with it, so the package record's strict parse
    (`strict_json`) shares it from a layer every reader may import.*"""
    seen: Dict[str, Any] = {}
    for key, value in pairs:
        if key in seen:
            raise ValueError(f"a JSON object states the key {key!r} twice")
        seen[key] = value
    return seen


class DuplicateKey(ValueError):
    """**A JSON object of a record states a key twice** (`strict_json`): the
    file is plain data that says two things, so it is not a `NotPlainData`,
    and a caller words it apart by this type. Its message is
    `refuse_duplicate_keys`' words. A type of its own because the parser
    raises a bare `ValueError` for other things too (a whole number past the
    interpreter's limit on digits, 4,300 by default): 2026-12-01, review
    PK-P1-R1."""


def strict_json(data: bytes, name: str, *, depth: int = 8, values: int = 200_000) -> Any:
    """**The strict parse of a small JSON record** (2026-12-01; the package
    format, `docs/working/packages/SPEC.md` A.4 step 4): the value `data`
    holds, named `name` in every refusal, or a refusal that says where and
    why, never the value.

    1. **Strict UTF-8**: a byte that does not decode is refused, never
       replaced. A byte-order mark decodes and then is refused by the parser.
    2. **`json.loads` with `refuse_duplicate_keys`**: a key stated twice
       raises a `DuplicateKey` with that function's words, which is not a
       `NotPlainData` (the file is plain data, but says two things), so a
       caller words it apart.
    3. **No NaN or Infinity**: the parser's constants are refused where they
       stand. A number too large for a float (``1e999``) parses as infinity
       and is refused by step 5, naming its place. A whole number too long
       for the interpreter to read (past its limit on digits, 4,300 by
       default) is refused where it stands ("holds a number too long to
       read").
    4. **Nesting deeper than the parser reads** (its `RecursionError`) is a
       refusal, never an error that escapes; so is any other `ValueError` of
       the parser ("is not JSON this reader reads").
    5. **Then `plain_data`**, within `depth` and `values`: the record format's
       own bounds (a record of a format that nests a few levels and holds a
       few thousand values, so a hostile one is refused naming where the walk
       stopped). A lone surrogate (JSON's ``"\\ud800"``) is refused naming
       its field, never echoed.

    The caller reads and bounds the bytes (it knows the most its record may
    be) and keeps their digest when it binds the record. Used by the package
    jobs' record readers (`src.kg.package_format`): a package's record and an
    import's record.

    Raises:
        DuplicateKey: step 2, `refuse_duplicate_keys`' words.
        NotPlainData: every other refusal (steps 1, 3, 4 and 5), naming the
            place where it is known. No other `ValueError` leaves the parse.
    """
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise NotPlainData(name, (), f"is not UTF-8: byte {exc.start} does not decode") from None

    def pairs(items: List[Tuple[str, Any]]) -> Dict[str, Any]:
        try:
            return refuse_duplicate_keys(items)
        except ValueError as exc:
            raise DuplicateKey(str(exc)) from None

    def constant(token: str) -> Any:
        raise NotPlainData(name, (), f"holds {token}, not a finite number")

    def integer(token: str) -> int:
        try:
            return int(token)
        except ValueError:
            raise NotPlainData(name, (), "holds a number too long to read") from None

    try:
        value = json.loads(text, object_pairs_hook=pairs, parse_constant=constant,
                           parse_int=integer)
    except (DuplicateKey, NotPlainData):
        raise
    except json.JSONDecodeError as exc:
        raise NotPlainData(name, (), f"is not JSON: {exc.msg} at line {exc.lineno}, "
                                     f"column {exc.colno}") from None
    except RecursionError:
        raise NotPlainData(name, (), f"nests deeper than {depth} levels") from None
    except ValueError:
        raise NotPlainData(name, (), "is not JSON this reader reads") from None
    plain_data(value, name, depth=depth, values=values)
    return value
