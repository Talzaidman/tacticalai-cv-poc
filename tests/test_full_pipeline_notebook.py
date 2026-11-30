import ast
import json
from pathlib import Path


def test_generated_notebook_defines_hash_helper_before_hashing_inputs():
    path = Path(__file__).parents[1]/'notebooks/colab_full_pipeline.ipynb'
    notebook = json.loads(path.read_text(encoding='utf-8'))
    first_code = next(cell for cell in notebook['cells'] if cell['cell_type'] == 'code')
    tree = ast.parse(''.join(first_code['source']))
    sha256_line = next(node.lineno for node in tree.body
                       if isinstance(node, ast.FunctionDef) and node.name == 'sha256')
    source_hash_line = next(node.lineno for node in tree.body
                            if isinstance(node, ast.Assign) and
                            any(isinstance(target, ast.Name) and target.id == 'source_hash'
                                for target in node.targets))

    assert sha256_line < source_hash_line
