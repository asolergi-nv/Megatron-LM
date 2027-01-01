## Gradient tests
### Overview of the components of this test
* Trains for one step to collect gradients
* Gradients are extracted from the optimizer state in the checkpoint. You can get
this behavior by setting adam's b1, b2 to 0, so each step will override the previous adam 
state. The gradients for the previous step are stored in adam's first momentum 
state. Make sure to include `--adam-beta1: 0.0` and `--adam-beta2: 0.0`.
* The comparison reads each per-parameter Adam first moment at its global shape through DCP.
* You should disable randomization such as dropout which would have different
patterns with a single global batch and/or model/data parallel shards of the 
features.
* You can use this approach to test different configurations that are expected 
to result in the same gradients, not just model parallel configurations.
* To add a new test that follows this pattern, you can copy/modify this directory and
register the test in a similar way into `tests/functional_tests/test_utils/recipes/gpt-grads.yaml`
or something similar.