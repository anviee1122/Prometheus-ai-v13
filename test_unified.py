import unittest
from unified import orchestrate
class UnifiedTests(unittest.IsolatedAsyncioTestCase):
    async def test_explicit(self):
        async def ai(*a): self.fail('Explicit routing should not call AI')
        async def execute(mode,q): return {'answer':mode+': '+q}
        r=await orchestrate('/logic A\nA',ai,execute)
        self.assertEqual(r['steps'],[{'mode':'logic','status':'completed'}])
    async def test_multiple(self):
        async def ai(*a): return '[{"mode":"research","query":"x"},{"mode":"hypothesis","query":"x"}]'
        async def execute(mode,q): return {'answer':'Evidence [1]','papers':[{'title':mode}]}
        r=await orchestrate('x',ai,execute)
        self.assertIn('Evidence [2]',r['answer']); self.assertEqual(len(r['papers']),2)
    async def test_reject(self):
        async def ai(*a): return '[{"mode":"shell","query":"x"}]'
        async def execute(*a): self.fail('Unexpected execution')
        with self.assertRaises(ValueError): await orchestrate('x',ai,execute)
