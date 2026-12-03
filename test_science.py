"""Independent numerical checks for the supplied mixed-PINN experiment."""
import importlib.util
import unittest
import numpy as np
import torch


class ScientificChecks(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('experiment'), 'Experiment is not implemented yet')
        import experiment
        self.m = experiment

    def test_material_inverse_is_exact(self):
        m = self.m
        a = np.loadtxt(m.ROOT / 'source/Elasticity_CP.txt')
        phase, diagnostics = m.recover_phase(a)
        self.assertEqual(phase.shape, (50, 50))
        self.assertLess(diagnostics['nodal_reconstruction_max_error'], 1e-12)
        self.assertTrue(set(np.unique(phase)).issubset({0, 1}))

    def test_spatial_derivatives_and_hard_conditions(self):
        m = self.m
        torch.manual_seed(12)
        model = m.MixedModel(m.read_config()).double()
        x = torch.tensor([[.17, .23], [.77, .65]], dtype=torch.float64, requires_grad=True)
        f, g = model.fields(x)
        for j in range(8):
            exact = torch.autograd.grad(f[:, j].sum(), x, retain_graph=True)[0]
            torch.testing.assert_close(g[:, j], exact, rtol=1e-10, atol=1e-12)
        b = torch.tensor([[0., .3], [1., .6], [.2, 0.], [.7, 1.]], dtype=torch.float64)
        f, _ = model.fields(b)
        torch.testing.assert_close(f[:2, 0], torch.zeros(2, dtype=torch.float64), atol=0, rtol=0)
        torch.testing.assert_close(f[2:, 1], torch.zeros(2, dtype=torch.float64), atol=0, rtol=0)
        torch.testing.assert_close(f[:2, 5], torch.tensor([1., 0.], dtype=torch.float64), atol=0, rtol=0)

    def test_three_dimensional_energy_has_correct_stress_derivative(self):
        m = self.m
        e = torch.tensor([[.1, -.2, .04]], dtype=torch.float64, requires_grad=True)
        t = torch.tensor([.8], dtype=torch.float64)
        E = torch.tensor([.3], dtype=torch.float64)
        stress, energy = m.elastic_state(e, t, E, m.read_config())
        actual = torch.autograd.grad(energy.sum(), e)[0]
        torch.testing.assert_close(actual, stress, rtol=1e-12, atol=1e-12)
        self.assertGreater(float(energy.detach()), 0.)

    def test_q4_linear_temperature_patch(self):
        m = self.m
        n = 4
        y, x = np.mgrid[0:n+1, 0:n+1] / n
        nodal = np.stack((np.zeros_like(x), np.zeros_like(x), 1-x), axis=-1)
        d = m.sample_q4(nodal, np.zeros((n,n), dtype=int), 'gauss2x2', m.read_config())
        np.testing.assert_allclose(d['reference'][:, 5], 1-d['xy'][:, 0], atol=1e-14)
        np.testing.assert_allclose(d['reference'][:, 6], .3, atol=1e-14)
        np.testing.assert_allclose(d['reference'][:, 7], 0, atol=1e-14)
        self.assertAlmostEqual(float(d['weights'].sum()), 1., places=13)

    def test_one_way_mechanical_gradient(self):
        m = self.m
        cfg = m.read_config()
        model = m.MixedModel(cfg).double()
        xy = torch.tensor([[.2,.3], [.7,.6]], dtype=torch.float64)
        batch = {'xy':xy, 'E':torch.full((2,),.3,dtype=torch.float64),
                 'k':torch.full((2,),.3,dtype=torch.float64),
                 'weights':torch.full((2,),.5,dtype=torch.float64)}
        terms = m.interior_terms(model,batch,cfg)
        loss = sum(v for k,v in terms.items() if k.startswith('M.'))
        grad = torch.autograd.grad(loss, list(model.thermal.parameters()), allow_unused=True)
        self.assertTrue(all(g is None or torch.count_nonzero(g)==0 for g in grad))


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
