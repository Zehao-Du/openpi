# data structure

## config, aloha, right arm

```json
{
  "config_name": "pi05_aloha_pick_place_30_v21_right_arm",
  "dataset": {
    "repo_id": "Zehao123/aloha_pick_place_30_v21",
    "format": "LeRobot v2.1",
    "fps": 30,
    "camera_shapes": {
      "observation.images.cam_high": [480, 640, 3],
      "observation.images.cam_left": [480, 640, 3],
      "observation.images.cam_right": [480, 640, 3]
    },
    "state_and_action_layout": {
      "shape": [
        14
      ],
      "left_arm": {
        "indices": [
          0,
          7
        ],
        "fields": [
          "left_joint_00",
          "left_joint_01",
          "left_joint_02",
          "left_joint_03",
          "left_joint_04",
          "left_joint_05",
          "left_gripper"
        ],
        "value":[0,0,0,0,0,0,0]
      },
      "right_arm": {
        "indices": [
          7,
          14
        ],
        "fields": [
          "right_joint_00",
          "right_joint_01",
          "right_joint_02",
          "right_joint_03",
          "right_joint_04",
          "right_joint_05",
          "right_gripper"
        ]
      }
    }
  },
  "shape_symbols": {
    "B": "batch size",
    "H": "action horizon",
    "L": "maximum prompt token length",
    "index_ranges": "half-open [start, end)"
  },
  "arms_used": [
    "right"
  ],
  "dataset_fields": {
    "observation.images.cam_high": "images.cam_high",
    "observation.images.cam_left": "images.cam_left_wrist",
    "observation.images.cam_right": "images.cam_right_wrist",
    "observation.state": "state",
    "action": "actions",
    "task": "prompt"
  },
  "model_input": {
    "image_preprocessing": "resize_with_pad to 224x224 after loading the 480x640 dataset image",
    "image": {
      "base_0_rgb": {
        "source": "images.cam_high",
        "shape": [
          "B",
          224,
          224,
          3
        ],
        "mask": true
      },
      "left_wrist_0_rgb": {
        "source": "images.cam_left_wrist",
        "shape": [
          "B",
          224,
          224,
          3
        ],
        "fill": 0,
        "mask": false
      },
      "right_wrist_0_rgb": {
        "source": "images.cam_right_wrist",
        "shape": [
          "B",
          224,
          224,
          3
        ],
        "mask": true
      }
    },
    "state": {
      "shape": [
        "B",
        32
      ],
      "zero_indices": [
        0,
        7
      ],
      "right_arm_indices": [
        7,
        14
      ],
      "padding_indices": [
        14,
        32
      ]
    },
    "tokenized_prompt": {
      "shape": [
        "B",
        200
      ],
      "includes_discretized_state": true
    }
  },
  "training_target": {
    "actions": {
      "shape": [
        "B",
        50,
        32
      ],
      "zero_indices": [
        0,
        7
      ],
      "right_arm_indices": [
        7,
        14
      ],
      "padding_indices": [
        14,
        32
      ]
    },
    "joint_actions": "delta from current state",
    "gripper_actions": "absolute",
    "loss_action_indices": [
      7,
      14
    ]
  },
  "inference": {
    "left_arm_state_zero": true,
    "left_camera_mask": false,
    "left_arm_output_zero": true
  },
  "debug_variant": {
    "name": "pi05_aloha_pick_place_30_v21_right_arm_debug_h8",
    "based_on": "pi05_aloha_pick_place_30_v21_right_arm",
    "action_horizon": 8,
    "max_prompt_tokens": 64
  }
}
```

## config, aloha, dual arm

```json
{
  "config_name": "pi05_aloha_pick_place_30_v21",
  "dataset": {
    "repo_id": "Zehao123/aloha_pick_place_30_v21",
    "format": "LeRobot v2.1",
    "fps": 30,
    "camera_shapes": {
      "observation.images.cam_high": [480, 640, 3],
      "observation.images.cam_left": [480, 640, 3],
      "observation.images.cam_right": [480, 640, 3]
    },
    "state_and_action_layout": {
      "shape": [
        14
      ],
      "left_arm": {
        "indices": [
          0,
          7
        ],
        "fields": [
          "left_joint_00",
          "left_joint_01",
          "left_joint_02",
          "left_joint_03",
          "left_joint_04",
          "left_joint_05",
          "left_gripper"
        ]
      },
      "right_arm": {
        "indices": [
          7,
          14
        ],
        "fields": [
          "right_joint_00",
          "right_joint_01",
          "right_joint_02",
          "right_joint_03",
          "right_joint_04",
          "right_joint_05",
          "right_gripper"
        ]
      }
    }
  },
  "shape_symbols": {
    "B": "batch size",
    "H": "action horizon",
    "L": "maximum prompt token length",
    "index_ranges": "half-open [start, end)"
  },
  "arms_used": [
    "left",
    "right"
  ],
  "dataset_fields": {
    "observation.images.cam_high": "images.cam_high",
    "observation.state": "state",
    "action": "actions",
    "task": "prompt"
  },
  "model_input": {
    "image_preprocessing": "resize_with_pad to 224x224 after loading the 480x640 dataset image",
    "image": {
      "base_0_rgb": {
        "source": "images.cam_high",
        "shape": [
          "B",
          224,
          224,
          3
        ],
        "mask": true
      },
      "left_wrist_0_rgb": {
        "source": null,
        "shape": [
          "B",
          224,
          224,
          3
        ],
        "fill": 0,
        "mask": false
      },
      "right_wrist_0_rgb": {
        "source": null,
        "shape": [
          "B",
          224,
          224,
          3
        ],
        "fill": 0,
        "mask": false
      }
    },
    "state": {
      "shape": [
        "B",
        32
      ],
      "data_indices": [
        0,
        14
      ],
      "padding_indices": [
        14,
        32
      ]
    },
    "tokenized_prompt": {
      "shape": [
        "B",
        200
      ],
      "includes_discretized_state": true
    }
  },
  "training_target": {
    "actions": {
      "shape": [
        "B",
        50,
        32
      ],
      "data_indices": [
        0,
        14
      ],
      "padding_indices": [
        14,
        32
      ]
    },
    "joint_actions": "delta from current state",
    "gripper_actions": "absolute",
    "loss_action_indices": [
      0,
      32
    ]
  },
  "debug_variant": {
    "name": "pi05_aloha_pick_place_30_v21_debug_h8",
    "based_on": "pi05_aloha_pick_place_30_v21",
    "action_horizon": 8,
    "max_prompt_tokens": 64
  }
}
```
