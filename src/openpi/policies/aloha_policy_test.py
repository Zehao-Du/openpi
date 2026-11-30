import numpy as np

from openpi.policies import aloha_policy


def test_right_arm_only_transforms_zero_left_arm_without_changing_right_arm():
    state = np.arange(14, dtype=np.float32)
    actions = np.arange(28, dtype=np.float32).reshape(2, 14)
    image = np.zeros((3, 2, 2), dtype=np.uint8)
    left_image = np.full((3, 2, 2), 17, dtype=np.uint8)
    right_image = np.full((3, 2, 2), 23, dtype=np.uint8)

    inputs = aloha_policy.AlohaInputs(adapt_to_pi=False, mask_left_arm=True)(
        {
            "images": {"cam_high": image, "cam_left_wrist": left_image, "cam_right_wrist": right_image},
            "state": state,
            "actions": actions,
        }
    )
    np.testing.assert_array_equal(inputs["image"]["left_wrist_0_rgb"], 0)
    assert not inputs["image_mask"]["left_wrist_0_rgb"]
    np.testing.assert_array_equal(inputs["image"]["right_wrist_0_rgb"], 23)
    assert inputs["image_mask"]["right_wrist_0_rgb"]
    np.testing.assert_array_equal(inputs["state"][:7], 0)
    np.testing.assert_array_equal(inputs["state"][7:], state[7:])
    np.testing.assert_array_equal(inputs["actions"][:, :7], 0)
    np.testing.assert_array_equal(inputs["actions"][:, 7:], actions[:, 7:])
    np.testing.assert_array_equal(state, np.arange(14, dtype=np.float32))
    np.testing.assert_array_equal(actions, np.arange(28, dtype=np.float32).reshape(2, 14))

    normalized = aloha_policy.MaskAlohaLeftArm()(
        {"state": np.full(32, -1.0), "actions": np.full((2, 32), -1.0)}
    )
    np.testing.assert_array_equal(normalized["state"][:7], 0)
    np.testing.assert_array_equal(normalized["actions"][:, :7], 0)

    outputs = aloha_policy.AlohaOutputs(adapt_to_pi=False, mask_left_arm=True)(
        {"actions": np.ones((2, 32), dtype=np.float32)}
    )["actions"]
    assert outputs.shape == (2, 14)
    np.testing.assert_array_equal(outputs[:, :7], 0)
    np.testing.assert_array_equal(outputs[:, 7:], 1)
