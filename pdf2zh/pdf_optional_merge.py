"""Merge the optional-content settings of imported PDF panels."""

from collections.abc import Iterable

import pikepdf

_CONFIG_NAME = "/Name"
_CONFIG_CREATOR = "/Creator"
_AUTO_CREATOR = object()


def _objgen(value):
    return (
        value.objgen
        if isinstance(value, pikepdf.Object) and value.is_indirect
        else None
    )


def _groups(properties):
    members = properties.get("/OCGs")
    if not isinstance(members, pikepdf.Array):
        return []
    groups = []
    seen = set()
    for group in members:
        reference = _objgen(group)
        if (
            reference is not None
            and reference not in seen
            and isinstance(group, pikepdf.Dictionary)
            and group.get("/Type") == pikepdf.Name("/OCG")
        ):
            groups.append(group)
            seen.add(reference)
    return groups


def _valid_properties(value):
    return isinstance(value, pikepdf.Dictionary) and bool(_groups(value))


def _group_ids(groups):
    return {_objgen(group) for group in groups}


def _refs(value, groups):
    if not isinstance(value, pikepdf.Array):
        return []
    allowed = _group_ids(groups)
    return [item for item in value if _objgen(item) in allowed]


def _default(properties):
    value = properties.get("/D")
    return value if isinstance(value, pikepdf.Dictionary) else pikepdf.Dictionary()


def _profile(properties, config=None):
    groups = _groups(properties)
    config = config if isinstance(config, pikepdf.Dictionary) else _default(properties)
    state = config.get("/BaseState")
    base = (
        "/OFF"
        if state == pikepdf.Name("/OFF")
        else ("/Unchanged" if state == pikepdf.Name("/Unchanged") else "/ON")
    )
    return {
        "groups": groups,
        "ids": _group_ids(groups),
        "config": config,
        "base": base,
        "on": _group_ids(_refs(config.get("/ON"), groups)),
        "off": _group_ids(_refs(config.get("/OFF"), groups)),
    }


def _filter_order(value, allowed):
    if not isinstance(value, pikepdf.Array):
        return None
    result = []
    for item in value:
        if isinstance(item, pikepdf.Array):
            nested = _filter_order(item, allowed)
            if nested:
                result.append(nested)
        elif _objgen(item) in allowed or isinstance(item, pikepdf.String):
            result.append(item)
    return pikepdf.Array(result) if result else None


def _usage_applications(profiles):
    result = []
    for profile in profiles:
        applications = profile["config"].get("/AS")
        if not isinstance(applications, pikepdf.Array):
            continue
        for application in applications:
            if not isinstance(application, pikepdf.Dictionary):
                continue
            if not isinstance(
                application.get("/Event"), pikepdf.Name
            ) or not isinstance(application.get("/Category"), pikepdf.Array):
                continue
            groups = profile["groups"]
            selected = (
                groups
                if "/OCGs" not in application
                else _refs(application.get("/OCGs"), groups)
            )
            if not selected:
                continue
            copied = pikepdf.Dictionary(dict(application.items()))
            copied["/OCGs"] = pikepdf.Array(selected)
            result.append(copied)
    return result


def _combined_intent(profiles):
    intents = []
    for profile in profiles:
        value = profile["config"].get("/Intent")
        if isinstance(value, pikepdf.Name):
            values = [value]
        elif isinstance(value, pikepdf.Array):
            values = [item for item in value if isinstance(item, pikepdf.Name)]
        else:
            values = [pikepdf.Name("/View")]
        for intent in values:
            if intent not in intents:
                intents.append(intent)
    if len(intents) == 1:
        return intents[0]
    return pikepdf.Array(intents)


def _off_groups(profile):
    off = profile["off"]
    return off | (profile["ids"] - profile["on"]) if profile["base"] == "/OFF" else off


def _panel_name(index):
    if index < 2:
        return ("Original", "Translation")[index]
    return f"Panel {index + 1}"


def _merge_profiles(profiles, *, selected=None, name=None, creator=_AUTO_CREATOR):
    all_groups = [group for profile in profiles for group in profile["groups"]]
    if selected is None:
        base = "/ON"
        on = set()
        off = set().union(*(_off_groups(profile) for profile in profiles))
    else:
        base = "/Unchanged"
        off = _off_groups(selected)
        on = selected["on"] if selected["base"] == "/Unchanged" else selected["ids"]
        on = on - off

    by_id = {_objgen(group): group for group in all_groups}
    result = {"/BaseState": pikepdf.Name(base)}
    if on:
        result["/ON"] = pikepdf.Array(by_id[ref] for ref in sorted(on) if ref in by_id)
    if off:
        result["/OFF"] = pikepdf.Array(
            by_id[ref] for ref in sorted(off) if ref in by_id
        )

    order, radio_groups, locked = [], [], []
    for index, profile in enumerate(profiles):
        config = profile["config"]
        nested = _filter_order(config.get("/Order"), profile["ids"])
        if nested:
            order.append(pikepdf.Array([pikepdf.String(_panel_name(index)), *nested]))
        raw_groups = config.get("/RBGroups")
        if isinstance(raw_groups, pikepdf.Array):
            for group in raw_groups:
                if isinstance(group, pikepdf.Array):
                    members = _refs(group, profile["groups"])
                    if len(members) > 1:
                        radio_groups.append(pikepdf.Array(members))
        locked.extend(_refs(config.get("/Locked"), profile["groups"]))
    if order:
        result["/Order"] = pikepdf.Array(order)
    if radio_groups:
        result["/RBGroups"] = pikepdf.Array(radio_groups)
    if locked:
        result["/Locked"] = pikepdf.Array(locked)

    applications = _usage_applications(profiles)
    if applications:
        result["/AS"] = pikepdf.Array(applications)
    result["/Intent"] = _combined_intent(profiles)
    modes = [profile["config"].get("/ListMode") for profile in profiles]
    if pikepdf.Name("/AllPages") in modes:
        result["/ListMode"] = pikepdf.Name("/AllPages")
    elif pikepdf.Name("/VisiblePages") in modes:
        result["/ListMode"] = pikepdf.Name("/VisiblePages")

    if name is None:
        names = [profile["config"].get(_CONFIG_NAME) for profile in profiles]
        names = [str(value) for value in names if isinstance(value, pikepdf.String)]
        if names:
            result[_CONFIG_NAME] = pikepdf.String(" + ".join(names))
    else:
        result[_CONFIG_NAME] = pikepdf.String(name)
    if creator is not _AUTO_CREATOR:
        if creator is not None:
            result[_CONFIG_CREATOR] = creator
    else:
        creators = [profile["config"].get(_CONFIG_CREATOR) for profile in profiles]
        creators = [value for value in creators if isinstance(value, pikepdf.String)]
        if creators and all(value == creators[0] for value in creators):
            result[_CONFIG_CREATOR] = creators[0]
    return pikepdf.Dictionary(result)


def _alternate_configurations(properties):
    result = []
    for owner, item in enumerate(properties):
        configs = item.get("/Configs")
        if not isinstance(configs, pikepdf.Array):
            continue
        for alternate in configs:
            if not isinstance(alternate, pikepdf.Dictionary):
                continue
            selected = _profile(item, alternate)
            if not selected["groups"]:
                continue
            profiles = [
                selected if index == owner else _profile(other)
                for index, other in enumerate(properties)
            ]
            label = alternate.get(_CONFIG_NAME)
            panel_name = _panel_name(owner)
            name = (
                f"{label} ({panel_name})"
                if isinstance(label, pikepdf.String)
                else panel_name
            )
            creator = alternate.get(_CONFIG_CREATOR)
            result.append(
                _merge_profiles(
                    profiles,
                    selected=selected,
                    name=name,
                    creator=creator if isinstance(creator, pikepdf.String) else None,
                )
            )
    return result


def merge_optional_content(properties: Iterable):
    """Merge mapped OCG settings while preserving distinct source group objects.

    Every /OCG must already be mapped into the same destination PDF. Repeated
    names remain separate groups. An alternate controls only its owner groups.
    """
    if not isinstance(properties, Iterable):
        return None
    valid = [item for item in properties if _valid_properties(item)]
    if not valid:
        return None
    if len(valid) == 1:
        return valid[0]

    profiles = [_profile(item) for item in valid]
    groups = [group for profile in profiles for group in profile["groups"]]
    output = {
        "/OCGs": pikepdf.Array(groups),
        "/D": _merge_profiles(profiles),
    }
    alternates = _alternate_configurations(valid)
    if alternates:
        output["/Configs"] = pikepdf.Array(alternates)
    return pikepdf.Dictionary(output)
