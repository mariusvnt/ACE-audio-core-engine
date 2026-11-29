"""The Source nodes' dropdown: the audio source, chosen on the node itself.

What a Source node reads is its proxy object in Geometry Nodes and its source's
group in shaders (source_nodes.py); a compile never reads the dropdown. The
dropdown is a Menu input of every Source group, fed to a Menu Switch whose items
are the file's sources, and ACE keeps the two the same:

- the user picks an item: the node is given that source;
- the source changes some other way (the panel, the Proxy Object field, a paste,
  a removed source): the dropdown follows.

To tell the two apart, a node keeps what they last agreed on (``SYNC_KEY``): the
switch's build, the dropdown's source and the node's source. A pick is a new item
while the node's source and the build stay the same. A switch made again has a
new build, since it resets the nodes' dropdowns. A group keeps the source of each
item (``ITEMS_KEY``), so renaming a source renames its item and the nodes that
picked it keep it.
"""

import secrets

from .. import utils
from ..vars import SOURCE_KIND, node_def
from .identity import group_kind, is_ace_group, node_kind
from .layout import arrange

MENU_NAME = "Source"
NONE_LABEL = "None"
SWITCH_NAME = "ACE Source Menu"
ITEMS_KEY = "ace_menu_sources"
BUILD_KEY = "ace_menu_build"
SYNC_KEY = "ace_menu_synced"

_followed: tuple | None = None  # the sources the dropdowns were last brought up to date with


def is_menu_socket(node, sock) -> bool:
    """True for a Source node's dropdown: a choice of the user's, never a setting a task reads."""
    return str(getattr(sock, "name", "") or "") == MENU_NAME and node_kind(node) == SOURCE_KIND


def scene_sources() -> list[tuple[str, str]]:
    """(stable id, name) of every scene's sources: the file's scenes share the Source groups."""
    import bpy  # type: ignore  # here and below: reading a definition imports this module without bpy

    found: dict[str, str] = {}
    for scene in getattr(bpy.data, "scenes", []) or []:
        for source in getattr(getattr(scene, "audiocore", None), "audio_sources", []) or []:
            uid = str(getattr(source, "stable_id", "") or "")
            if uid:
                found.setdefault(uid, str(source.name or "Source"))
    return list(found.items())


def _item_names(sources) -> list[str]:
    """One distinct item name per source: Blender would number a repeated one itself."""
    names: list[str] = []
    taken = {NONE_LABEL}
    for _uid, name in sources:
        candidate, number = name, 1
        while candidate in taken:
            number += 1
            candidate = f"{name} ({number})"
        taken.add(candidate)
        names.append(candidate)
    return names


# The groups


def _interface_input(group, name: str):
    return next(
        (item for item in group.interface.items_tree
         if getattr(item, "in_out", None) == "INPUT" and getattr(item, "name", "") == name),
        None,
    )


def _ensure_socket(group) -> None:
    """The Menu input, above Proxy Object. Added to the interface as it is: links to the group's nodes stay."""
    if _interface_input(group, MENU_NAME) is not None:
        return
    item = group.interface.new_socket(MENU_NAME, in_out="INPUT", socket_type="NodeSocketMenu")
    item.description = "The audio source this node reads"
    proxy = _interface_input(group, "Proxy Object")
    if proxy is not None:
        group.interface.move(_interface_input(group, MENU_NAME), proxy.position)


def _switch_is_wired(switch) -> bool:
    return bool(switch is not None and switch.inputs["Menu"].is_linked and switch.outputs[0].is_linked)


def _build_switch(group):
    """The Menu Switch, with the "None" item only; None while the group has no internals to hold it.

    Every item is 0 and the switch is added to the BPM's sample (or value), which changes
    nothing and makes Blender count the dropdown as used, so it isn't greyed out.
    """
    old = group.nodes.get(SWITCH_NAME)
    if old is not None:
        group.nodes.remove(old)
    group_in = next((n for n in group.nodes if n.type == "GROUP_INPUT"), None)
    group_out = next((n for n in group.nodes if n.type == "GROUP_OUTPUT"), None)
    bpm_name = str(node_def(*SOURCE_KIND)["outputs"][1][1])
    target = group_out.inputs.get(bpm_name) if group_out is not None else None
    if group_in is None or target is None or not target.links:
        return None
    feeder = target.links[0].from_socket
    switch = group.nodes.new("GeometryNodeMenuSwitch")
    switch.name = SWITCH_NAME
    switch.label = "Source dropdown (adds 0)"
    switch.data_type = "FLOAT"
    while len(switch.enum_items):
        switch.enum_items.remove(switch.enum_items[0])
    switch.enum_items.new(NONE_LABEL)
    group.links.new(group_in.outputs[MENU_NAME], switch.inputs["Menu"])
    if group.bl_idname == "ShaderNodeTree":
        add = feeder.node if feeder.node.get("ace_source_menu_add") else None
        if add is None:
            add = group.nodes.new("ShaderNodeMath")
            add.operation = "ADD"
            add["ace_source_menu_add"] = True
            group.links.new(feeder, add.inputs[0])
            group.links.new(add.outputs[0], target)
        group.links.new(switch.outputs[0], add.inputs[1])
    else:
        group.links.new(switch.outputs[0], feeder.node.inputs["Index"])
    group[ITEMS_KEY] = [""]
    group[BUILD_KEY] = secrets.token_hex(4)
    # A menu input gets its items from the Menu Switch it feeds: its default is set after the link.
    _interface_input(group, MENU_NAME).default_value = NONE_LABEL
    return switch


def _set_items(group, switch, sources) -> bool:
    """The switch's items are "None" and then *sources*; an item that stays keeps its identity.

    True when they changed.
    """
    wanted = [""] + [uid for uid, _name in sources]
    names = [NONE_LABEL] + _item_names(sources)
    items = switch.enum_items
    stored = [str(v) for v in group.get(ITEMS_KEY, [])]
    if stored == wanted and [item.name for item in items] == names:
        return False
    for index in reversed(range(len(stored))):
        if stored[index] not in wanted:
            items.remove(items[index])
            del stored[index]
    for target, uid in enumerate(wanted):
        if uid not in stored:
            items.new(f"ACE new {target}")
            stored.append(uid)
        at = stored.index(uid)
        if at != target:
            items.move(at, target)
            stored.insert(target, stored.pop(at))
    renamed = [i for i, name in enumerate(names) if items[i].name != name]
    for i in renamed:  # two passes: sources may swap names
        items[i].name = f"ACE renaming {i}"
    for i in renamed:
        items[i].name = names[i]
    group[ITEMS_KEY] = stored
    return True


def ensure_group(group, sources=None) -> bool:
    """Give a Source group its dropdown, listing *sources*; False for any other group."""
    if group is None or group.library is not None or group_kind(group) != SOURCE_KIND:
        return False
    if not any(n.type == "GROUP_OUTPUT" for n in group.nodes):
        return False
    sources = scene_sources() if sources is None else sources
    _ensure_socket(group)
    switch = group.nodes.get(SWITCH_NAME)
    built = not _switch_is_wired(switch) or len(group.get(ITEMS_KEY, [])) != len(switch.enum_items)
    if built:
        switch = _build_switch(group)
    if switch is None:
        return False
    if _set_items(group, switch, sources) or built:
        arrange(group)  # the switch has a row per item
    return True


def refresh_groups() -> None:
    import bpy  # type: ignore

    sources = scene_sources()
    for group in list(bpy.data.node_groups):
        with utils.logged_errors("source_menu.refresh_groups"):
            ensure_group(group, sources)


# The nodes


def _fed_by_proxy_link(node) -> bool:
    proxy = node.inputs.get("Proxy Object")
    return proxy is not None and bool(proxy.is_linked)


def _chosen(node) -> str | None:
    """The source id of the dropdown's item ("" for "None"), or None when it shows no item."""
    group = node.node_tree
    switch = group.nodes.get(SWITCH_NAME)
    value = str(node.inputs[MENU_NAME].default_value or "")
    if switch is None:
        return None
    return next((str(uid) for item, uid in zip(switch.enum_items, group.get(ITEMS_KEY, [])) if item.name == value), None)


def show_source(node) -> None:
    """Set the dropdown to the source *node* reads. Writes only what is out of date.

    A node whose Proxy Object is linked gets its source from the link: its dropdown is hidden.
    """
    from .source_nodes import node_source_id

    group = getattr(node, "node_tree", None)
    if not ensure_group(group):
        return
    sock = node.inputs.get(MENU_NAME)
    if sock is None or sock.is_linked:
        return
    hide = _fed_by_proxy_link(node)
    if bool(sock.hide) != hide:
        sock.hide = hide
    current = node_source_id(node)
    uids = [str(v) for v in group.get(ITEMS_KEY, [])]
    shown = current if current in uids else ""
    name = group.nodes[SWITCH_NAME].enum_items[uids.index(shown)].name
    if str(sock.default_value or "") != name:
        sock.default_value = name
    state = [str(group.get(BUILD_KEY, "")), shown, current]
    if [str(v) for v in node.get(SYNC_KEY, [])] != state:
        node[SYNC_KEY] = state


def _source_with_id(uid: str, scene):
    """(source, its scene), looking in *scene* first."""
    import bpy  # type: ignore

    for owner in [scene, *bpy.data.scenes]:
        for source in getattr(getattr(owner, "audiocore", None), "audio_sources", []) or []:
            if source.stable_id == uid:
                return source, owner
    return None, None


def sync_node(node, scene) -> None:
    """Apply a pick made in the dropdown of Source node *node*, else set the dropdown to its source."""
    from .source_nodes import clear_node_source, node_source_id, set_node_source

    group = getattr(node, "node_tree", None)
    sock = node.inputs.get(MENU_NAME)
    synced = [str(v) for v in node.get(SYNC_KEY, [])]
    if (sock is not None and not sock.is_linked and not _fed_by_proxy_link(node) and len(synced) == 3
            and group is not None and synced[0] == str(group.get(BUILD_KEY, ""))):
        chosen = _chosen(node)
        if chosen is not None and chosen != synced[1] and node_source_id(node) == synced[2]:
            if not chosen:
                clear_node_source(node, scene)
            else:
                source, owner = _source_with_id(chosen, scene)
                if source is not None:
                    set_node_source(node, source, owner)
    show_source(node)


def sync_tree(tree, scene) -> None:
    """Sync the dropdown of every Source node of a tree the user edits."""
    if tree is None or getattr(tree, "library", None) is not None or is_ace_group(tree):
        return
    for node in list(getattr(tree, "nodes", []) or []):
        if node_kind(node) == SOURCE_KIND:
            with utils.logged_errors("source_menu.sync_tree"):
                sync_node(node, scene)


def sync_all(scene) -> None:
    """Bring every Source group and node of the file up to date."""
    global _followed
    import bpy  # type: ignore

    from .source_nodes import editable_trees

    sources = tuple(scene_sources())
    refresh_groups()
    lights = [light.node_tree for light in bpy.data.lights if getattr(light, "node_tree", None) is not None]
    for tree in [*editable_trees(), *lights]:
        sync_tree(tree, scene)
    _followed = sources


def follow_sources(scene) -> None:
    """sync_all when a source was added, removed or renamed since the last one."""
    if tuple(scene_sources()) != _followed:
        sync_all(scene)


def forget_followed() -> None:
    """After a file load: the next follow_sources syncs whatever the sources are."""
    global _followed
    _followed = None
