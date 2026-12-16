"""Check the direct trajectory map independently of the carrier and solver."""
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
import torch

import phase1 as flow
from direct_basis import DirectPINN,DirectPredictor,orthogonalization


class DirectPredictorTest(TestCase):
    def test_initial_conditions_and_derivatives_without_solver(self):
        rng=np.random.default_rng(42)
        initial=rng.uniform([0,flow.RADIUS,-.4,-1.2],
                            [flow.L,flow.H-flow.RADIUS,1.5,1.2],(10,4))
        elapsed=rng.uniform(.06,4.90,len(initial))
        torch.manual_seed(42)
        model=DirectPINN()
        torch.nn.init.normal_(model.layers[-1].weight,std=.05)
        predictor=DirectPredictor(model,orthogonalization())

        def forbidden(*args,**kwargs):
            raise AssertionError("Carrier or solver called during direct prediction.")

        with (patch.object(flow,"carrier",forbidden),patch.object(flow,"local_state",forbidden),
              patch.object(flow,"reference",forbidden)):
            np.testing.assert_array_equal(predictor.predict(initial,0),initial)
            h=1e-6
            state=predictor.predict(initial,elapsed)
            derivative=(predictor.predict(initial,elapsed+h)[:,:2]
                        -predictor.predict(initial,elapsed-h)[:,:2])/(2*h)
            np.testing.assert_allclose(state[:,2:],derivative,rtol=1e-6,atol=5e-8)


if __name__=="__main__":
    main()
