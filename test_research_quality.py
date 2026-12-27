import unittest
from research_quality import citation_audit, compute_verification_meter
class CitationTests(unittest.TestCase):
    def test_invalid_and_metadata(self):
        a=citation_audit('Claims [1, 2] and [9].',[{'excerpt':'text'},{'excerpt':''}])
        self.assertEqual(a['invalid_ids'],[9]); self.assertEqual(a['metadata_only_ids'],[2])
    def test_no_citations(self):
        self.assertEqual(citation_audit('No references',[])['cited_ids'],[])
    def test_verification_meter_tiers(self):
        m_proved = compute_verification_meter('logic', 'Entailed: B is implied')
        self.assertEqual(m_proved['tone'], 'proved')
        self.assertEqual(m_proved['score'], 100)

        m_fallacy = compute_verification_meter('logic', 'Counterexample found: A=True, B=False')
        self.assertEqual(m_fallacy['tone'], 'contradicted')

        m_sym = compute_verification_meter('symbolic_solve', 'Roots: [-2, 2]')
        self.assertEqual(m_sym['tone'], 'proved')

        m_fake_cit = compute_verification_meter('research', 'See [9].', refs=[{'excerpt': 'real'}])
        self.assertEqual(m_fake_cit['tone'], 'contradicted')
        self.assertLess(m_fake_cit['score'], 50)

        m_grounded = compute_verification_meter('research', 'Confirmed [1].', refs=[{'excerpt': 'water boils at 100C'}])
        self.assertEqual(m_grounded['tone'], 'verified')

        m_llm = compute_verification_meter('chat', 'Plain draft', refs=[])
        self.assertEqual(m_llm['tone'], 'llm_only')
