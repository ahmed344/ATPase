import unittest

import numpy as np
import pandas as pd
import xarray as xr
import yaml
from scipy.special import logit
from scipy.stats import binom, halfnorm, multivariate_normal

from hierarchical_bayes.age_models import morphology_design, nuclear_designs, nuclear_model
from hierarchical_bayes.cohort import DEFAULT
from hierarchical_bayes.nuclear_inputs import NuclearData
from hierarchical_bayes.nuclear_model import fitted_draws


class AgeMatchedModelTests(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load(DEFAULT.read_text())
        self.sections = pd.DataFrame({"section": ["a", "b", "c"], "participant": ["C2", "C2", "P1"],
                                      "group": ["Control", "Control", "Patient"], "excluded": [1, 1, 1],
                                      "benchmark": [7, 7, 7]})

    def test_one_patient_section_and_repeated_native_labels(self):
        fibers = pd.DataFrame([dict(group=s.group, person=s.participant, image_id=s.section, label=i,
                                    area_um2=i+10., fiber_type=t)
                               for s in self.sections.itertuples() for i, t in
                               [(1, "type_1"), (5, "type_2"), (8, "unresolved")]])
        for mode, count in (("typed", 6), ("all", 9)):
            design = morphology_design(fibers, "area_um2", mode, self.cfg["priors"])
            self.assertEqual(design.cells.n.sum(), count)
            self.assertEqual(design.scale_names, ["section", "section_type"] if mode == "typed" else ["section"])
            self.assertEqual(design.matrix.shape[1], len(design.fixed_sd) + len(design.random_index))
            self.assertFalse(any(name.startswith("person") for name in design.coefficient_names))
            for name in design.coefficient_names:
                if name.startswith("section/"):
                    np.testing.assert_array_equal(design.matrix[:, design.coefficient_names.index(name)],
                                                  design.cells.image_id.eq(name.split("/")[1]))

    def test_strict_cutoffs_denominators_and_equal_section_weighting(self):
        # A confirmed central nucleus can coexist with an unresolved overlap.
        fibers = pd.DataFrame([dict(section=s, minimum=m, reason=reason, unresolved=u, scored=int(np.isfinite(m)),
                                    radial_eligible=np.isfinite(m) and not reason and u == 0)
                               for s in self.sections.section for m, reason, u in [
                                   (.24, "", 1), (.25, "", 0), (.75, "", 0), (.8, "", 0),
                                   (np.nan, "", 0), (np.nan, "", 1), (np.nan, "QC", 0)]])
        data = NuclearData(fibers, self.sections, (.75,), (), None, {})
        internal, central, radial = nuclear_designs(data, .25)
        for design, expected in ((internal, 2), (central, 1)):
            np.testing.assert_array_equal(design.cells.positive, [expected] * 3)
            np.testing.assert_array_equal(design.cells.n, [5] * 3)
            np.testing.assert_array_equal(design.cells.indeterminate, [1] * 3)
        np.testing.assert_array_equal(radial.cells.n, [3] * 3)
        post = xr.Dataset({"section_logit": (("chain", "draw", "section"), logit([[[.1, .5, .8]]]))},
                          coords={"section": self.sections.section.to_numpy()})
        _, difference = fitted_draws(central, post)
        self.assertAlmostEqual(difference.item(), 50.)
        _, difference = fitted_draws(radial, post)
        self.assertAlmostEqual(difference.item(), .5)
        for alternate in (False, True):
            model = nuclear_model(radial, self.cfg["nuclear"]["priors"], alternate)
            self.assertFalse(any("person" in name for name in model.named_vars))
            self.assertTrue(np.isfinite(model.compile_logp()(model.initial_point())))

    def test_section_logit_density_matches_integrated_fixed_effects(self):
        import pytensor
        from hierarchical_bayes.nuclear_model import NuclearDesign
        priors = self.cfg["nuclear"]["priors"]
        cells = self.sections[["section"]].assign(positive=[6, 40, 50], n=[130, 170, 72])
        design = NuclearDesign("centralization", self.sections, cells, False, False, .25)
        patient = self.sections.group.eq("Patient").to_numpy(float)
        fixed_cov = priors["intercept"]**2 + priors["group"]**2 * np.outer(patient, patient)
        for alternate in (False, True):
            model = nuclear_model(design, priors, alternate)
            eta = model.replace_rvs_by_values([model["section_logit"]])[0]
            transform = pytensor.function(model.value_vars, eta, on_unused_input="ignore")
            logp = model.compile_logp()
            constants = []
            for sd in (.08, .5, 1.4):
                point = model.initial_point()
                point["section_sd_log__"] = np.log(sd)
                coords = [key for key in point if key != "section_sd_log__"]
                for key in coords:
                    point[key] += np.arange(point[key].size) * .2 + .3
                logits = transform(**point)
                # The coordinate map is affine at fixed sd, so unit steps give its exact Jacobian.
                jac = []
                for key in coords:
                    for j in range(len(point[key])):
                        stepped = point[key].copy()
                        stepped[j] += 1
                        jac.append(transform(**dict(point, **{key: stepped})) - logits)
                expected = (binom.logpmf(cells.positive, cells.n, 1 / (1 + np.exp(-logits))).sum()
                            + multivariate_normal.logpdf(logits, cov=fixed_cov + sd**2 * np.eye(len(cells)))
                            + halfnorm.logpdf(sd, scale=priors["section"]) + np.log(sd)
                            + np.linalg.slogdet(jac).logabsdet)
                constants.append(logp(point) - expected)
            np.testing.assert_allclose(constants, constants[0], atol=1e-8)
