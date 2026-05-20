import warnings
from pathlib import Path


def parse_object_names(filename):
    """
    Reads a file of object names and returns a dict mapping canonical names to lists of synonyms.
    Expected file format: 'canonical: alt1, alt2, ...'
    """
    object_dict = {}
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or ':' not in line:
                continue
            canonical, alts_str = line.split(':', 1)
            canonical = canonical.strip()
            alt_list = [alt.strip() for alt in alts_str.split(',') if alt.strip()]
            object_dict[canonical] = alt_list
    return object_dict


def load_actions_dict(synonyms_file, allowed_verbs=None):
    """
    Load action synonyms from a text file (canonical: syn1, syn2 format).
    If allowed_verbs is given, filter to only those verbs.
    """
    raw = parse_object_names(synonyms_file)
    if allowed_verbs is not None:
        raw = {k: v for k, v in raw.items() if k in allowed_verbs}
    return raw


def load_param_type(spec, base_dir):
    """
    Given a param_type specification from YAML, return a
    dict {canonical: [synonyms]}.

    Supported spec formats:
      {"file": "relative/path.txt"}  – load from synonym file
      {"values": ["a", "b", ...]}    – inline list (canon = ref)
    """
    if "file" in spec:
        return parse_object_names(str(base_dir / spec["file"]))
    elif "values" in spec:
        return {v: [v] for v in spec["values"]}
    else:
        raise ValueError(f"Unsupported param_type spec: {spec}")


def build_actions_dict(is_stl=False):
    """
    DEPRECATED: Use load_actions_dict() with a synonym file instead.
    Returns a dictionary mapping canonical actions to lists of action synonyms.
    """
    warnings.warn(
        "build_actions_dict() is deprecated. Use load_actions_dict() with a synonym file.",
        DeprecationWarning,
        stacklevel=2,
    )
    actions = {
        "search":       ["locate", "find", "look for", "search for"],
        "pickup":       ["pick up", "grab", "retrieve", "collect"],
        "deliver":      ["deliver", "drop off", "hand over", "transport"],
        "idle":         ["idle", "wait", "remain still", "stand by"],
        "go_home":      ["return to base", "go home", "return home", "go back to base"],
        "communicate":  ["talk to", "communicate with", "establish communication with"],
        "deliver_aid":  ["give aid to", "deliver aid to", "provide assistance to"],
        "record":       ["record", "begin recording", "take a video of"],
        "photo":        ["photograph", "take a picture of", "take a photo of"],
        "avoid":        ["avoid", "stay away from", "do not go near"],
        "get_help":     ["call for help", "request assistance", "get help"],
        "change":       ["change", "switch", "set", "update"],
        "wash_gripper": ["wash your hands", "clean your hands"],
        "retrieve":     ["retrieve", "fetch", "grab", "pick up"],
        "chop":         ["chop", "dice", "cut up", "slice", "prep"],
        "cook":         ["cook", "prepare", "heat up"],
        "preheat":      ["preheat", "warm up", "heat up"],
        "turn_off":     ["turn off", "switch off", "shut down"],
        "turn_on":      ["turn on", "switch on", "power on"],
        "serve":        ["serve", "bring out", "plate and serve"],
    }
    return actions


__all__ = ['parse_object_names', 'load_actions_dict', 'load_param_type', 'build_actions_dict']
