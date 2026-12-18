"""Parameter layout and callback binding only."""

import hou


def parameters():
    group = hou.ParmTemplateGroup()

    def slider(n, label, default, lo, hi):
        group.append(
            hou.IntParmTemplate(
                n,
                label,
                1,
                default_value=(default,),
                min=lo,
                max=hi,
                min_is_strict=True,
                max_is_strict=True,
            )
        )

    group.append(hou.IntParmTemplate("first", "First Frame", 1, default_value=(1,)))
    group.append(hou.IntParmTemplate("last", "Last Frame", 1, default_value=(64,)))
    slider("steps", "Samples per Frame", 4, 1, 16)
    group.append(
        hou.StringParmTemplate(
            "extra",
            "Extra Offsets [0, 1)",
            1,
            default_value=("",),
            help="Additional fractional samples within each frame, e.g. 0.125 0.875.",
        )
    )
    group.append(
        hou.ToggleParmTemplate(
            "native",
            "Use Native Cloth Subframes",
            default_value=False,
            help="Off: interpolate integer cloth samples. The collider is always sampled at the requested times.",
        )
    )
    group.append(
        hou.FloatParmTemplate(
            "limit",
            "Max Displacement (mm, 0 = Off)",
            1,
            default_value=(0.0,),
            min=0.0,
            max=100.0,
            min_is_strict=True,
        )
    )
    group.append(
        hou.FloatParmTemplate(
            "gap",
            "Contact Gap (mm)",
            1,
            default_value=(7.0,),
            min=0.2,
            max=25.0,
            min_is_strict=True,
        )
    )
    slider("rings", "Mask Expansion (edges)", 4, 0, 12)
    slider("padding", "Frame Padding", 3, 0, 12)
    slider("iterations", "NeDO Iterations", 55, 1, 120)
    group.append(
        hou.FloatParmTemplate(
            "bend",
            "Extra Smoothing",
            1,
            default_value=(0.0,),
            min=0.0,
            max=20.0,
            min_is_strict=True,
            max_is_strict=True,
        )
    )
    group.append(
        hou.StringParmTemplate("weight", "Optional Point Mask", 1, default_value=("",))
    )
    btn = hou.ButtonParmTemplate("bake", "Bake Repair")
    btn.setScriptCallbackLanguage(hou.scriptLanguage.Python)
    btn.setScriptCallback("kwargs['node'].hdaModule().bake(kwargs['node'])")
    group.append(btn)
    verify = hou.ButtonParmTemplate("verify", "Verify Entire Clip")
    verify.setScriptCallbackLanguage(hou.scriptLanguage.Python)
    verify.setScriptCallback("kwargs['node'].hdaModule().verify(kwargs['node'])")
    group.append(verify)
    group.append(
        hou.ToggleParmTemplate(
            "delivery",
            "Strict Export",
            default_value=False,
            help="Recheck the full input clip on each cook. Reject missing samples and unresolved contacts.",
        )
    )
    for name, label, file in [
        ("interpreter", "External Python", "$AI_CLOTH_PYTHON"),
        ("worker", "Worker Script", "$AI_CLOTH_ROOT/scripts/solve.py"),
    ]:
        group.append(
            hou.StringParmTemplate(
                name,
                label,
                1,
                default_value=(file,),
                string_type=hou.stringParmType.FileReference,
            )
        )
    clip = hou.DataParmTemplate("clip", "Embedded Repair", 1)
    clip.hide(True)
    group.append(clip)
    return group
