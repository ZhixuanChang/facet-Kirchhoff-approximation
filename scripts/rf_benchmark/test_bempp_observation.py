"""BEM observation controls, runnable without the optional BEM installation."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch
import os
import tempfile
import sys
import numpy as np

RUNNER = Path(__file__).resolve().parents[1] / "bempp-benchmark/run_bempp_benchmark.py"
spec = importlib.util.spec_from_file_location("run_bempp_benchmark", RUNNER)
bem = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = bem
spec.loader.exec_module(bem)


class ObservationTests(unittest.TestCase):
    def test_point_source_normalization(self):
        sources = np.array([[0., 0., 0.]])
        points = np.array([[.003, .002, .009], [-.004, .001, .014]]).T
        normals = np.array([[0., 0., 1.], [1., 0., 0.]]).T
        for frequency in (11718.75, 750000., 1746093.75):
            k = 2 * np.pi * frequency / 1480.
            r = np.linalg.norm(points, axis=0)
            expected = 997. * np.exp(1j*k*r) / (4*np.pi*r)
            derivative = expected * (1j*k - 1/r) * np.sum(points*normals, axis=0)/r
            actual, actual_derivative = bem.matched_incident_blocks(
                points, normals, frequency, sources, np.ones(1), 1480., 997.)
            np.testing.assert_allclose(actual, expected, rtol=2e-14)
            np.testing.assert_allclose(actual_derivative, derivative, rtol=2e-14)
            step = 1e-8
            plus = bem.matched_incident_blocks(points+step*normals, normals,
                frequency, sources, np.ones(1), 1480., 997.)[0]
            minus = bem.matched_incident_blocks(points-step*normals, normals,
                frequency, sources, np.ones(1), 1480., 997.)[0]
            np.testing.assert_allclose(actual_derivative, (plus-minus)/(2*step), rtol=3e-7)

    def test_collocated_ports_have_finite_scattered_field(self):
        nodes = np.zeros((32, 8, 3))
        nodes[:,:,0] = np.arange(32)[:,None] * .0006
        calls = []
        def potential(points):
            calls.append(points.copy())
            return np.full(points.shape[1], 1+2j)
        result = bem.scattered_receive(nodes, np.full(8, 1/8), potential)
        np.testing.assert_array_equal(result, np.full(32, 1+2j))
        self.assertTrue(np.isfinite(result).all())
        self.assertEqual(calls[0].shape, (3, 256))

    def test_no_target_scattered_response_is_zero(self):
        result = bem.scattered_receive(np.zeros((32,8,3)), np.full(8,1/8),
                                       lambda points: np.zeros(points.shape[1]))
        np.testing.assert_array_equal(result, np.zeros(32))

    def test_legacy_receiver_mode(self):
        nodes, weights = bem.port_rule()
        self.assertEqual(nodes.shape, (32,4,3))
        np.testing.assert_allclose(weights, .25)
        source = np.array([[0.,0.,0.]])
        point = np.array([[0.,0.,.01]])
        actual = bem.incident_field(point, 750000., source, np.ones(1))
        np.testing.assert_allclose(actual, np.exp(1j*np.pi*10)/.01)

    @unittest.skipUnless(os.environ.get("RF_BEMPP_NUMERICAL") == "1",
                         "Set RF_BEMPP_NUMERICAL=1 on the locked benchmark host")
    def test_direct_potential_matches_point_source_sphere(self):
        from scipy.special import spherical_jn, spherical_yn, eval_legendre
        from bempp_cl.api.operators.boundary import helmholtz
        from bempp_cl.api.operators.boundary.sparse import identity
        from bempp_cl.api.operators.potential import helmholtz as potential
        from bempp_cl.api.linalg import gmres
        api = bem.bempp_api()
        api.DEFAULT_PRECISION = "double"
        grid = bem.sphere_grid(api, 4)
        space = api.function_space(grid, "P", 1)
        source = np.array([[0., 0., -7.5]])
        probes = np.array([[0.,0.,-7.5], [2.,0.,-7.5], [-2.,1.,-7.5]])
        for k in (.078125, np.pi, 5.):
            @api.callable(complex=True, vectorized=True)
            def rhs_callable(x, n, domain_index, result):
                incident, derivative = bem.matched_incident_blocks(
                    x, n, k*1500/(2*np.pi), source, np.ones(1), 1500., 1000.)
                result[:] = incident + (1j/k)*derivative
            lhs = (.5*identity(space,space,space)
                   - helmholtz.double_layer(space,space,space,k)
                   + (1j/k)*helmholtz.hypersingular(space,space,space,k))
            solution, info = gmres(lhs, api.GridFunction(space,fun=rhs_callable),
                                    tol=1e-8, restart=500, maxiter=4000)
            self.assertEqual(info, 0)
            actual = potential.double_layer(space,probes.T,k).evaluate(solution)[0]
            order = np.arange(45)
            hankel_prime = (spherical_jn(order,k,derivative=True)
                            + 1j*spherical_yn(order,k,derivative=True))
            coefficient = -spherical_jn(order,k,derivative=True)/hankel_prime
            rs = np.linalg.norm(source[0])
            source_hankel = spherical_jn(order,k*rs)+1j*spherical_yn(order,k*rs)
            exact = []
            for point in probes:
                r = np.linalg.norm(point)
                cosine = np.dot(point,source[0])/(r*rs)
                hankel = spherical_jn(order,k*r)+1j*spherical_yn(order,k*r)
                exact.append(1000j*k/(4*np.pi)*np.sum((2*order+1)*coefficient
                             * source_hankel*hankel*eval_legendre(order,cosine)))
            error = bem.relative(actual, exact)
            print(f"point-source scattered ka={k:.8g} relative={error:.8g}", flush=True)
            self.assertTrue(np.isfinite(actual).all())
            self.assertLess(error, .03)
            # Source-separated points provide a second representation control.
            incident = bem.matched_incident_blocks(probes[1:].T,
                np.zeros((3,2)), k*1500/(2*np.pi), source, np.ones(1),1500.,1000.)[0]
            total = incident + actual[1:]
            np.testing.assert_allclose(total-incident, actual[1:], rtol=2e-12, atol=1e-12)

    @unittest.skipUnless(os.environ.get("RF_BEMPP_NUMERICAL") == "1",
                         "Set RF_BEMPP_NUMERICAL=1 on the locked benchmark host")
    def test_legacy_worker_output_fields_and_center_receivers(self):
        from bempp_cl.api.operators.potential import helmholtz as potential
        api = bem.bempp_api()
        grid = bem.sphere_grid(api, 3, offset=(0,0,bem.DEPTH), radius=bem.SPHERE_RADIUS)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with patch.object(potential,"double_layer",wraps=potential.double_layer) as evaluate:
                result = bem.rf_task(api,grid,"dense128","double",directory,max_frequencies=1)
            centers = np.column_stack(((np.arange(32)-15.5)*bem.PITCH,
                                        np.zeros(32),np.zeros(32)))
            np.testing.assert_array_equal(evaluate.call_args.args[1],centers.T)
            with np.load(directory/"response.npz") as response:
                self.assertEqual(set(response.files), {"H","D","frequencies","time"})
                self.assertEqual(response["H"].shape,(32,1))
                self.assertEqual(response["D"].shape,(32,256))
                self.assertTrue(np.isfinite(response["H"]).all())
            self.assertEqual(len(result["iterations"]),1)
            self.assertEqual(result["elements"],512)


if __name__ == "__main__":
    unittest.main()
