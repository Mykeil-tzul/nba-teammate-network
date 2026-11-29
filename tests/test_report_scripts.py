"""Validate generated inline JavaScript before publishing the report."""
import re,subprocess,unittest
from pathlib import Path
class ScriptTests(unittest.TestCase):
 def test_report_javascript_parses(self):
  html=(Path(__file__).resolve().parents[1]/'reports/index.html').read_text()
  scripts=re.findall(r'<script[^>]*>(.*?)</script>',html,re.S)
  self.assertTrue(scripts)
  for script in scripts:
   result=subprocess.run(['node','--check'],input=script,text=True,capture_output=True)
   self.assertEqual(result.returncode,0,result.stderr)
