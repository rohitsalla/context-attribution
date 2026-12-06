"""Validate the eight-page paper and export page previews, without retaining a PDF."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import fitz
P=Path(__file__).resolve().parent
EXPECTED_STYLE='67a960f35da6fecb5a0ce0202fa400459f4c8bb6c294f1a3fdd82fbbd39244c2'
assert hashlib.sha256((P/'neurips_2025.sty').read_bytes()).hexdigest()==EXPECTED_STYLE,'Official style changed'
subprocess.run([sys.executable,str(P/'generate_tables.py')],check=True)
engine=shutil.which('tectonic')
if not engine:raise RuntimeError('Install Tectonic to compile the official NeurIPS style')
preview=P/'preview';preview.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(prefix='context-attribution-neurips-') as temp:
 subprocess.run([engine,'--untrusted','--keep-logs','--keep-intermediates','--outdir',temp,'main.tex'],cwd=P,check=True)
 log=Path(temp,'main.log').read_text()
 for problem in ('Overfull \\hbox','Overfull \\vbox','There were undefined references','undefined citations'):
  assert problem not in log,problem
 with fitz.open(Path(temp,'main.pdf')) as doc:
  assert len(doc)==8,f'Expected 8 total pages including references/contributions, got {len(doc)}'
  text='\n'.join(p.get_text() for p in doc)
  for name in ('Rohit Salla','Haissam Adam','Vikram Muruganandam','Manoj Saravanan'):
   assert name in text,name
  assert 'Both H1 and H2 are unmet' in text.replace('\n',' ')
  for i,page in enumerate(doc,1):
   page.get_pixmap(matrix=fitz.Matrix(1.6,1.6),alpha=False).save(preview/f'page-{i}.png')
  counts=[len(page.get_text().split()) for page in doc]
 # Store a portable resolved bibliography; compilation products otherwise remain temporary.
 shutil.copyfile(Path(temp,'main.bbl'),P/'main.bbl')
 evidence={'pages':8,'includes_references_and_member_roles':True,'style_source':'https://media.neurips.cc/Conferences/NeurIPS2025/Styles.zip','style_sha256':EXPECTED_STYLE,'source_sha256':hashlib.sha256((P/'main.tex').read_bytes()).hexdigest(),'members_sha256':hashlib.sha256((P/'members.tex').read_bytes()).hexdigest(),'words_per_page':counts,'exported_formats':['LaTeX','BibTeX','PNG'],'pdf_delivered':False,'overfull_boxes':0,'undefined_references':0}
 (P/'verification.json').write_text(json.dumps(evidence,indent=2)+'\n')
print('Verified eight pages, unchanged official style, resolved citations, authors and primary outcomes; exported eight PNG previews, no PDF')
