import copy
import importlib.util
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('h3_unified_test_package', ROOT/'__init__.py',
                                            submodule_search_locations=[str(ROOT)])
PACKAGE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = PACKAGE
SPEC.loader.exec_module(PACKAGE)
compiler = sys.modules[SPEC.name+'.compiler']

class Single(unittest.TestCase):
 def test_limits(self):
  d=json.loads((ROOT/'examples/scripts/minimal.json').read_text())
  for sec in range(5,16):
   self.assertEqual(compiler.compile_script(json.dumps(d),sec)['nominal_seconds'],sec)
  for bad in [1,4,16,30,True,7.5]:
   self.assertRaises(compiler.ScriptError,compiler.compile_script,json.dumps(d),bad)
   d['segments'][0]['duration']=bad
   self.assertRaises(compiler.ScriptError,compiler.compile_script,json.dumps(d),15)
   d['segments'][0]['duration']=15
  d['segments']*=2
  self.assertRaises(compiler.ScriptError,compiler.compile_script,json.dumps(d),15)
 def test_dispatch(self):
  script=(ROOT/'examples/scripts/minimal.json').read_text()
  image=object()
  refs=compiler.collect_materials(images={'图片1':image})
  with patch.object(PACKAGE,'backend_class') as backend:
   impl=backend.return_value.return_value
   impl.generate.return_value={'result':('video','path')}
   out=PACKAGE.H3UnifiedCreation().generate(refs,script,total_seconds=0)
   self.assertEqual(out['result'][:2],('video','path'))
   impl.generate.assert_called_once()
   self.assertEqual(impl.generate.call_args.kwargs['duration_seconds'],15)

 def test_material_caps(self):
  def slots(n):return {str(i):object() for i in range(1,n+1)}
  compiler.collect_materials(slots(9),slots(2),slots(1))
  for counts in [(10,0,0),(0,4,0),(0,0,4),(9,3,1)]:
   self.assertRaises(compiler.ScriptError,compiler.collect_materials,*map(slots,counts))
  d=json.loads((ROOT/'examples/scripts/minimal.json').read_text())
  d['references'][0]['slot']=10
  self.assertRaises(compiler.ScriptError,compiler.compile_script,json.dumps(d))
