"""Run from a clean hython process. The generated asset embeds playback and bake modules."""

import sys
from pathlib import Path
import hou

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ai_cloth.ui.parameters import parameters


def build(output):
    if hou.isUIAvailable() or output.exists():
        raise RuntimeError("Use headless hython and a new output path.")
    output.parent.mkdir(parents=True, exist_ok=True)
    folder = ROOT / "src/ai_cloth/houdini"
    modules = ["geometry", "cache", "process", "controller"]
    source = "\n\n".join(
        (folder / (m + ".py")).read_text(encoding="utf8") for m in modules
    )
    compile(source, "PythonModule", "exec")
    geo = hou.node("/obj").createNode("geo")
    sub = geo.createNode("subnet")
    playback = sub.createNode("python", "PLAYBACK")
    for i in range(2):
        playback.setInput(i, sub.indirectInputs()[i])
    playback.setDisplayFlag(True)
    playback.setRenderFlag(True)
    playback.parm("python").set((folder / "playback.py").read_text(encoding="utf8"))
    asset = sub.createDigitalAsset(
        name="aic::garment_repair::1.0",
        description="AI Cloth Repair | Mesh",
        min_num_inputs=2,
        max_num_inputs=2,
        hda_file_name=output.as_posix(),
    )
    definition = asset.type().definition()
    definition.setParmTemplateGroup(parameters())
    definition.addSection("PythonModule", source)
    definition.setExtraFileOption("PythonModule/IsPython", True)
    assert callable(asset.hdaModule().bake) and asset.parm("clip")
    print(output)


if __name__ == "__main__":
    build(
        Path(sys.argv[1]).resolve()
        if len(sys.argv) > 1
        else ROOT / "build/AI_Cloth_Repair.hda"
    )
