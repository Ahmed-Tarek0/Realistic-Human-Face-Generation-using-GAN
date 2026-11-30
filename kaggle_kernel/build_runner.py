"""Build the Kaggle runner notebook (kaggle_kernel/run_face_gan.ipynb).

Why a runner? The Kaggle CLI (`kaggle kernels output`) returns the files written to /kaggle/working
and the log, but not the executed notebook itself. The runner embeds face_gan.ipynb, executes it
with nbconvert inside the Kaggle GPU session, and saves the executed copy (with all outputs) to
/kaggle/working, so it comes back with `kaggle kernels output`.

Usage (from the project root):
    python kaggle_kernel/build_runner.py
    kaggle kernels push -p kaggle_kernel
"""
import base64
import os

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "..", "face_gan.ipynb")

# Embed the notebook without its outputs (they are recreated when it runs on Kaggle)
project_notebook = nbformat.read(SOURCE, as_version=4)
for cell in project_notebook.cells:
    if cell.cell_type == "code":
        cell.outputs = []
        cell.execution_count = None
encoded = base64.b64encode(nbformat.writes(project_notebook).encode("utf-8")).decode("ascii")

runner_code = f'''# Write the embedded project notebook to /kaggle/working and execute it with nbconvert
import base64
import subprocess

NOTEBOOK_PATH = "/kaggle/working/face_gan.ipynb"
NOTEBOOK_B64 = "{encoded}"

with open(NOTEBOOK_PATH, "wb") as notebook_file:
    notebook_file.write(base64.b64decode(NOTEBOOK_B64))

command = ["jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
           "--ExecutePreprocessor.timeout=-1", "--ExecutePreprocessor.kernel_name=python3", NOTEBOOK_PATH]
process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
line = process.stdout.readline()
while line != "":
    print(line, end="", flush=True)
    line = process.stdout.readline()
if process.wait() != 0:
    raise RuntimeError("Executing face_gan.ipynb failed, see the log above.")
print("Executed notebook saved to", NOTEBOOK_PATH)
'''

runner = new_notebook(cells=[
    new_markdown_cell("# Face GAN (DCGAN) - Kaggle runner\n\n"
                      "Executes the project notebook `face_gan.ipynb` on the Kaggle GPU and saves the executed "
                      "copy, the generated samples and the trained models to `/kaggle/working`."),
    new_code_cell(runner_code),
])
runner.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbformat.write(runner, os.path.join(HERE, "run_face_gan.ipynb"))
print("Wrote kaggle_kernel/run_face_gan.ipynb")
