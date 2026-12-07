"""Build the self-contained final experiment notebook."""
import base64
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def markdown(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def python(source):
    return {"cell_type": "code", "metadata": {}, "source": source.splitlines(keepends=True),
            "execution_count": None, "outputs": []}


def build():
    contents = io.BytesIO()
    names = sorted((ROOT / "sr").glob("*.py"))
    names.extend(ROOT / name for name in ("requirements.txt", "configs/final.json"))
    with zipfile.ZipFile(contents, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in names:
            archive.write(path, path.relative_to(ROOT))
    payload = base64.b64encode(contents.getvalue()).decode("ascii")

    cells = [
        markdown(
            "# APS360 · Degradation-conditioned 2× super-resolution\n\n"
            "The experiment compares three residual CNNs trained on the 800 official DIV2K pairs. "
            "The follow-up uses the frozen checkpoints to test degradation severity and conditioning at inference.\n\n"
            "### Project setup\n\n"
            "This cell extracts the experiment source into the Colab workspace and installs the Python dependencies."
        ),
        python(
            "from pathlib import Path\nimport base64\nimport io\nimport os\nimport subprocess\n"
            "import sys\nimport zipfile\n\n"
            "ROOT = Path('/content/aps360_final_project')\nROOT.mkdir(parents=True, exist_ok=True)\n"
            f"SOURCE_ZIP = '{payload}'\n"
            "with zipfile.ZipFile(io.BytesIO(base64.b64decode(SOURCE_ZIP))) as archive:\n"
            "    archive.extractall(ROOT)\n"
            "os.chdir(ROOT)\n"
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'], check=True)\n"
        ),
        markdown(
            "### Runtime and checkpoint storage\n\n"
            "This cell uses CUDA when available and otherwise uses the CPU. It records the device and PyTorch version. "
            "Google Drive stores the checkpoints and run metadata so training can resume after a runtime reset."
        ),
        python(
            "import torch\n"
            "DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
            "DEVICE_NAME = torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'CPU'\n"
            "print('Device:', DEVICE_NAME, '| PyTorch:', torch.__version__)\n"
            "USE_DRIVE = True\nRUN_NAME = 'aps360_final_800_v1'\nFIT_ORIGINAL_MODELS = False\n"
            "if USE_DRIVE:\n"
            "    from google.colab import drive\n"
            "    drive.mount('/content/drive')\n"
            "    RUN_DIR = Path('/content/drive/MyDrive') / RUN_NAME\n"
            "else:\n"
            "    RUN_DIR = ROOT / 'runs' / RUN_NAME\n"
            "if not FIT_ORIGINAL_MODELS and not (RUN_DIR / 'test' / 'COMPLETE.json').is_file():\n"
            "    from google.colab import files\n"
            "    uploaded = files.upload()\n"
            "    if len(uploaded) != 1:\n"
            "        raise ValueError('One original Colab results archive is required.')\n"
            "    RUN_DIR = ROOT / 'frozen_export'\n"
            "    required = ['FROZEN.json', 'data_manifest.json', 'test/COMPLETE.json',\n"
            "                'test/manifest.json', 'test/per_image.csv']\n"
            "    required += [f'{arm}/best.pt' for arm in ('clean', 'mixed', 'conditioned')]\n"
            "    with zipfile.ZipFile(io.BytesIO(next(iter(uploaded.values())))) as archive:\n"
            "        for relative in required:\n"
            "            target = RUN_DIR / relative\n"
            "            target.parent.mkdir(parents=True, exist_ok=True)\n"
            "            target.write_bytes(archive.read('results/' + relative))\n"
            "print('Run directory:', RUN_DIR)\n"
        ),
        markdown(
            "### Training and checkpoint selection\n\n"
            "The fit stage records the original validation-selected checkpoints after training from scratch. "
            "The default follow-up uses the saved checkpoints."
        ),
        python(
            "def run_stage(stage):\n"
            "    subprocess.run([sys.executable, '-m', 'sr.final_experiment', stage, "
            "'--config', 'configs/final.json', '--out', str(RUN_DIR), '--device', DEVICE], check=True)\n"
            "\n"
            "if FIT_ORIGINAL_MODELS and not (RUN_DIR / 'FROZEN.json').is_file():\n"
            "    run_stage('fit')\n"
            "print((RUN_DIR / 'FROZEN.json').read_text())\n"
        ),
        markdown(
            "### Held-out evaluation\n\n"
            "The test stage scores bicubic and the frozen models on the reserved DIV2K split and Set14. "
            "It records per-image PSNR and SSIM and generates comparison figures."
        ),
        python(
            "if FIT_ORIGINAL_MODELS and not (RUN_DIR / 'test' / 'COMPLETE.json').is_file():\n"
            "    run_stage('test')\n"
            "print((RUN_DIR / 'test' / 'COMPLETE.json').read_text())\n"
        ),
        markdown(
            "### Severity sweep and conditioning ablation\n\n"
            "The follow-up checks the hashes of the original checkpoints and held-out pairs. "
            "It compares the four methods across severity levels and varies the supplied level for the conditioned "
            "checkpoint. It records paired PSNR and SSIM, photograph-level intervals and matched image comparisons."
        ),
        python(
            "EXTENSION = RUN_DIR / 'extension'\n"
            "if not (EXTENSION / 'COMPLETE.json').is_file():\n"
            "    subprocess.run([sys.executable, '-m', 'sr.final_sweep', '--run', str(RUN_DIR), "
            "'--out', str(EXTENSION), '--device', DEVICE], check=True)\n"
            "print((EXTENSION / 'COMPLETE.json').read_text())\n"
        ),
        markdown(
            "### Results archive\n\n"
            "This cell packages the follow-up scores, figures, source and checkpoint hashes in "
            "`aps360_final_revision_results.zip` and downloads it."
        ),
        python(
            "from google.colab import files\n"
            "output = ROOT / 'aps360_final_revision_results.zip'\n"
            "if not (EXTENSION / 'COMPLETE.json').is_file():\n"
            "    raise RuntimeError('Follow-up evaluation results are missing.')\n"
            "with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:\n"
            "    for path in sorted(EXTENSION.rglob('*')):\n"
            "        if path.is_file() and path.suffix != '.tmp':\n"
            "            archive.write(path, Path('extension') / path.relative_to(EXTENSION))\n"
            "    archive.writestr('final_source.zip', base64.b64decode(SOURCE_ZIP))\n"
            "files.download(str(output))\n"
        ),
    ]
    for index, cell in enumerate(cells):
        cell["id"] = f"aps360-final-{index:02}"
    notebook = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {
        "name": "APS360_Final_Colab.ipynb"}, "kernelspec": {
        "display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4, "nbformat_minor": 5}
    path = ROOT / "notebooks/APS360_Final_Colab.ipynb"
    path.write_text(json.dumps(notebook, indent=1) + "\n")


if __name__ == "__main__":
    build()
