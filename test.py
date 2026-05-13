import os
import cv2
import json
import base64
import argparse
import numpy as np
from tqdm import tqdm
import time
from datetime import datetime

import torch
from torch.utils.data import DataLoader

from lib.core.config import cfg, update_config
from lib.utils.train_utils import worker_init_fn
from lib.utils.eval_utils import evaluation
from lib.utils.img_utils import encode_llm_image
from lib.utils.mesh_utils import build_vertex_neighbors_from_faces
from lib.utils.text_utils import build_local_adjacency_text
from lib.utils.func_utils import make_json_serializable, strip_json_fence
from lib.utils.llm_utils import UnifiedLLMClient
from lib.utils.vis_utils import ContactRenderer
from lib.utils.contact_utils import refine_vertex_contact_across_adjacent_parts, augment_contact_parts_with_adjacency_prior, validate_contact_parts, is_all_zero_dense_pred, augment_contact_parts_with_threshold_orientation_prior, build_full_contact_part_grids_dict, build_vertex_contact_from_part_grids_dict_simple, validate_dense_grids_for_selected_parts, salvage_dense_grids_for_selected_parts, refine_vertex_contact_within_parts, validate_shape_consistency_between_grid_files


def request_interaction_reasoning(
    chatgpt,
    model_name,
    img_base64,
    prompt_text,
    prior_reasoning_text=None,
    force_recheck_no_contact=False,
):
    instructions = (
        "Describe the hand-object interaction in free-form text."
        "If more than one hand is present in the image, reason about which hand is the right hand based on the person's orientation and other body parts."
        "If a person is facing the camera, note that visual left and right may be reversed from the person's own left and right."
        "Differentiate left and right hand using the thumb-pinky arrangement together with whether the hand is shown from the palmar side or the dorsal side."
        "Only describe the hand-object interaction for the right hand."
        "Carefully separate the thumb, index, middle, ring, and pinky, including partially occluded fingers, and reason first about the overall action and then about the detailed hand-object interaction."
        "Use the prior order thumb, index, middle, ring, and pinky when identifying fingers. If the object is long or large, consider support from non-adjacent fingers as well. Accurately localize each finger and the object to reason about their interaction."
        "Also reason about non-finger hand regions, including the back-of-hand regions behind each finger, the central palm, the palm regions under the bases of the fingers, the radial and ulnar side of the palm, the proximal palm near the wrist, the knuckles, the thumb-base region, and the webspaces between fingers."
        "No JSON. No markdown. "
        "Be concrete and image-specific."
    )

    user_text = prompt_text

    if force_recheck_no_contact:
        user_text += (
            "\n\nRecheck instruction:\n"
            "A previous reasoning concluded that the right hand may have no contact.\n"
            "Please verify again very carefully whether the right hand truly has absolutely no contact at all.\n"
            "Check for subtle support, stabilization, side-contact, grazing contact, partial fingertip contact, palm-side support, and partially occluded contact.\n"
            "Only conclude no contact if you are highly certain that the right hand does not contact the object in any meaningful or slight way."
        )

        if prior_reasoning_text is not None and len(prior_reasoning_text.strip()) > 0:
            user_text += (
                "\n\nPrevious reasoning to re-check:\n"
                + prior_reasoning_text.strip()
            )

    response = chatgpt.responses.create(
        model=model_name,
        instructions=instructions,
        input=[{
            "role": "user",
            "content": [
                {"type": "input_image", "image_url": f"data:image/jpeg;base64,{img_base64}", "detail": "high"},
                {"type": "input_text", "text": user_text},
            ]
        }],
    )

    reasoning_text = response.output_text.strip() if response is not None else ""
    return response, reasoning_text


def request_part_contact_prediction(
    chatgpt,
    model_name,
    img_base64,
    seg_base64,
    prompt_text,
    grid_shape_info,
    reasoning_text,
    max_trials=2,
):
    instructions = (
        "Return exactly one JSON object. "
        "No explanation. No markdown. "
        "Note that contact threshold is 3.5 cm, meaning that you should predict contact quite generously. "
        "Output format: {'contact_parts':[part_a_name, part_b_name, ...]} only. "
        "Use only part names from the provided list."
    )

    canonical_part_names = sorted(grid_shape_info.keys())
    part_list_text = json.dumps(canonical_part_names, ensure_ascii=False)

    last_error = None
    last_response = None
    raw_output = ""
    current_reasoning_text = reasoning_text
    did_empty_recheck = False

    for attempt in range(max_trials):
        if attempt == 0:
            user_text = (
                "Stage 0 interaction reasoning:\n"
                + current_reasoning_text
                + "\n\n"
                + prompt_text
                + "\n\n"
                + "Part names:\n"
                + part_list_text
            )
        else:
            user_text = (
                "Stage 0 interaction reasoning:\n"
                + current_reasoning_text
                + "\n\n"
                + "Your previous output was invalid.\n"
                + f"Error: {last_error}\n\n"
                "Return exactly one JSON object with this format:\n"
                '{"contact_parts":["part name 1","part name 2"]}\n\n'
                "Use only part names from this list:\n"
                + part_list_text
            )

        response = chatgpt.responses.create(
            model=model_name,
            instructions=instructions,
            input=[{
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": f"data:image/jpeg;base64,{img_base64}", "detail": "high"},
                    {"type": "input_image", "image_url": f"data:image/png;base64,{seg_base64}", "detail": "high"},
                    {"type": "input_text", "text": user_text},
                ]
            }],
        )

        last_response = response
        raw_output = strip_json_fence(response.output_text)

        try:
            pred_data = json.loads(raw_output)
            contact_parts = validate_contact_parts(pred_data, grid_shape_info)

            if len(contact_parts) == 0 and not did_empty_recheck:
                _, rechecked_reasoning_text = request_interaction_reasoning(
                    chatgpt=chatgpt,
                    model_name=model_name,
                    img_base64=img_base64,
                    prompt_text=(
                        "Re-evaluate whether the right hand truly has no contact with the object. "
                        "Be careful about subtle, partial, side, stabilizing, grazing, and occluded contact."
                    ),
                    prior_reasoning_text=current_reasoning_text,
                    force_recheck_no_contact=True,
                )
                current_reasoning_text = rechecked_reasoning_text
                did_empty_recheck = True
                continue

            return last_response, contact_parts, raw_output, current_reasoning_text

        except Exception as e:
            last_error = str(e)

    return last_response, [], raw_output, current_reasoning_text


def request_dense_contact_prediction(
    chatgpt,
    model_name,
    img_base64,
    seg_base64,
    prompt_text,
    selected_parts,
    grid_shape_info,
    reasoning_text,
    adjacency_dict=None,
    max_trials=4,
):
    if len(selected_parts) == 0:
        return None, {}, '{"note":"no contact parts selected"}'

    # Important policy:
    # once stage 1 selected at least one contact part,
    # stage 0 no-contact reasoning should no longer force dense all-zero output.
    force_positive_dense = len(selected_parts) > 0

    instructions = (
        "Return exactly one JSON object. "
        "No explanation. No markdown. "
        "Only output dense binary grids for the selected contact parts. "
        "Use only 0 or 1. "
        "Include all selected parts if possible. "
        "Each grid must exactly match the required row structure."
    )

    dense_spec = {
        part_name: {
            "num_rows": grid_shape_info[part_name]["num_rows"],
            "row_lengths": grid_shape_info[part_name]["row_lengths"],
        }
        for part_name in selected_parts
    }
    dense_spec_text = json.dumps(dense_spec, ensure_ascii=False, separators=(",", ":"))

    local_adjacency_text = ""
    if adjacency_dict is not None and len(selected_parts) > 0:
        local_adjacency_text = build_local_adjacency_text(selected_parts, adjacency_dict)

    last_error = None
    last_response = None
    last_raw_output = ""
    best_partial_pred = {}
    best_partial_raw_output = ""

    for attempt in range(max_trials):
        if attempt == 0:
            user_text = (
                "Stage 1 selected contact parts already exist for this sample.\n"
                "Therefore, do not treat the sample as globally no-contact.\n\n"
                + "Stage 0 interaction reasoning (may be conservative and should not override selected parts):\n"
                + reasoning_text
                + "\n\n"
                + prompt_text
                + "\n\n"
                + "Selected contact parts:\n"
                + json.dumps(selected_parts, ensure_ascii=False)
                + "\n\n"
                + "Local adjacency among selected contact parts:\n"
                + local_adjacency_text
                + "\n\n"
                + "Dense grid specification:\n"
                + dense_spec_text
                + "\n\n"
                + "If a part is selected as contact, do not return an all-zero grid for every selected part.\n"
                + "Keep dense contact spatially coherent across adjacent selected parts when plausible.\n"
                + "If two adjacent selected parts belong to one continuous support region, avoid leaving small artificial gaps near their boundary."
            )
        else:
            missing_parts = [p for p in selected_parts if p not in best_partial_pred]

            user_text = (
                "Stage 1 selected contact parts already exist for this sample.\n"
                "Therefore, do not treat the sample as globally no-contact even if earlier reasoning sounded conservative.\n\n"
                + "Stage 0 interaction reasoning (for reference only):\n"
                + reasoning_text
                + "\n\n"
                + "Your previous output was invalid, incomplete, or too conservative for the same sample.\n"
                + f"Validation error: {last_error}\n\n"
                + "Previously generated output:\n"
                + last_raw_output
                + "\n\n"
                + "Selected contact parts:\n"
                + json.dumps(selected_parts, ensure_ascii=False)
                + "\n\n"
                + "Local adjacency among selected contact parts:\n"
                + local_adjacency_text
                + "\n\n"
                + "Return exactly one JSON object.\n"
                + "Only include the selected parts.\n"
                + "Use only 0 or 1.\n"
                + "Each grid must exactly match this specification:\n"
                + dense_spec_text
                + "\n\n"
                + "Do not output all-zero dense grids for all selected parts.\n"
                + "If selected parts exist, predict positive dense contact for them or they will be replaced by full-one fallback.\n"
                + "Keep dense contact spatially coherent across adjacent selected parts when plausible.\n"
                + "If two adjacent selected parts belong to one continuous support region, avoid leaving small artificial gaps near their boundary.\n"
                + "\n\n"
                + "These selected parts are still missing or invalid and should be corrected if possible:\n"
                + json.dumps(missing_parts, ensure_ascii=False)
            )

        response = chatgpt.responses.create(
            model=model_name,
            instructions=instructions,
            input=[{
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": f"data:image/jpeg;base64,{img_base64}", "detail": "high"},
                    {"type": "input_image", "image_url": f"data:image/png;base64,{seg_base64}", "detail": "high"},
                    {"type": "input_text", "text": user_text},
                ]
            }],
        )

        last_response = response
        last_raw_output = strip_json_fence(response.output_text)

        try:
            pred_data = json.loads(last_raw_output)

            pred_data = validate_dense_grids_for_selected_parts(
                pred_data=pred_data,
                selected_parts=selected_parts,
                grid_shape_info=grid_shape_info,
            )

            if force_positive_dense and is_all_zero_dense_pred(pred_data):
                last_error = "All selected parts were predicted as zero despite non-empty selected_parts."
                continue

            return last_response, pred_data, last_raw_output

        except Exception as e:
            last_error = str(e)

            try:
                maybe_pred_data = json.loads(last_raw_output)
                partial_pred = salvage_dense_grids_for_selected_parts(
                    pred_data=maybe_pred_data,
                    selected_parts=selected_parts,
                    grid_shape_info=grid_shape_info,
                )

                if len(partial_pred) > len(best_partial_pred):
                    best_partial_pred = partial_pred
                    best_partial_raw_output = last_raw_output

            except Exception:
                pass

    # If we have partial valid output, use it only when it is not globally all-zero.
    if len(best_partial_pred) > 0:
        if not (force_positive_dense and is_all_zero_dense_pred(best_partial_pred)):
            return last_response, best_partial_pred, best_partial_raw_output

    # Final policy:
    # if stage 1 selected parts exist, never allow final dense output to be globally all-zero.
    fallback_pred = build_full_contact_part_grids_dict(
        grid_shape_info=grid_shape_info,
        selected_parts=selected_parts,
    )
    return last_response, fallback_pred, last_raw_output


parser = argparse.ArgumentParser(description='Test ContactPrompt')
parser.add_argument('--test_name', type=str, default='MOW', help='dataset name for evaluation')
parser.add_argument(
    '--agent_model',
    type=str,
    default='gpt-5.5',
    choices=['gpt-5.5', 'claude-opus-4.7', 'claude-sonnet-4.6'],
    help='agent model for MLLM contact reasoning'
)
args = parser.parse_args()


############## Agent LLM ###############
MODEL_CONFIG = {
    "gpt-5.5": {
        "provider": "openai",
        "api_model": "gpt-5.5",
        "save_name": "gpt-5.5",
    },
    "claude-opus-4.7": {
        "provider": "anthropic",
        "api_model": "claude-opus-4-7",
        "save_name": "claude-opus-4.7",
    },
    "claude-sonnet-4.6": {
        "provider": "anthropic",
        "api_model": "claude-sonnet-4-6",
        "save_name": "claude-sonnet-4.6",
    },
}

agent_cfg = MODEL_CONFIG[args.agent_model]
run_id = f"{args.test_name.lower()}_{agent_cfg['save_name']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
while os.path.exists(os.path.join("experiments_test", run_id)):
    time.sleep(1)
    run_id = f"{args.test_name.lower()}_{agent_cfg['save_name']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
chatgpt = UnifiedLLMClient(provider=agent_cfg["provider"])
############## Agent LLM ###############


# Import dataset
exec(f'from data.{args.test_name}.dataset import {args.test_name}')


# Set device as CUDA
torch.set_num_threads(cfg.DATASET.workers) # Limit Torch
os.environ["OMP_NUM_THREADS"] = "4" # Limit OpenMP (NumPy, MKL)
os.environ["MKL_NUM_THREADS"] = "4" # Limit MKL operations


# Initialize directories
experiment_dir = os.path.join("experiments_test", run_id)
os.makedirs(experiment_dir, exist_ok=True)


# Load config
update_config(test_name=args.test_name, exp_dir=experiment_dir)

############## Dataset ###############
test_dataset = eval(f'{cfg.DATASET.test_name}')()
############## Dataset ###############


############# Dataloader #############
test_dataloader = DataLoader(test_dataset, batch_size=cfg.TEST.batch, shuffle=False, num_workers=cfg.DATASET.workers, pin_memory=True, drop_last=False, worker_init_fn=worker_init_fn)
############# Dataloader #############



from lib.core.config import logger
logger.info(f"Run ID: {run_id}")
logger.info(f"Experiment dir: {experiment_dir}")
logger.info(f"# of test samples: {len(test_dataset)}")


############################### Test Loop ###############################
eval_result = {
    'cont_pre': [None for _ in range(len(test_dataset))],
    'cont_rec': [None for _ in range(len(test_dataset))],
    'cont_f1': [None for _ in range(len(test_dataset))],
    }

test_iterator = tqdm(enumerate(test_dataloader), total=len(test_dataloader), leave=False)


############# Load Prompts #############
stage0_prompt_text = """
Describe the hand-object interaction visible in the image.

First, explicitly reason about the viewing geometry before predicting contact:
- determine whether the hand is upside down by comparing the vertical positions of the fingertips and the palm, taking into account the overall body orientation in the image. if arm is from upper side of image, it is usually upside down.
- describe right hand out of two hands (if applicable) invert your reasoning if determined as upside down and thus right hand would mostly be in left side of image
- describe the camera viewpoint relative to the right hand
- describe if object center is far from hand center.
- describe the strength of grasp and reason about occluded hand region's participation of grasp and corresponding contact
- describe which hand surface is more visible from the camera: palmar, dorsal, radial, ulnar, or mixed
- describe whether the hand is viewed from front, back, side, oblique, top-down, bottom-up, or a strongly foreshortened angle
- describe which fingers or hand regions are clearly visible, partially occluded, self-occluded, or hidden behind the object
- if holding pen or pencil like object, describe if webspace, palm at finger base, and palm region between thumb finger and index finger are involved (also describe about thenar)
- if holding pen or pencil like object, carefully examine if pen is deep into hand with palmar region involved or pinched with fingers and webspace support
- if holding pen or pencil like object, examine if thumb is wrapping index and middle finger or directly pinching the object and examine the strength of grasp based on this.
- if holding pen or pencil like object, clearly examine if fingertips are involved in contact
- if holding pen or pencil like object, clearly examine main fingers that support the object based on the object trajectory
- if holding pen or pencil like object, examine the person is doing abnormal grasping
- use this viewpoint reasoning to avoid confusing visible surface appearance with true physical contact location

Then describe the hand-object interaction.

Focus on:
- reason whether hands are upside down, using arm orientation.
- determine left vs right hand using the thumb–pinky direction together with whether the visible surface is palmar or dorsal.
- if hands are upside down and dorsal region is visible, right hand should have thumb on right side of image and pinky on left side of image and usually right hand is on left region of image if hands are upside down.
- reason about the distance between object center and hand center and if object center is far from hand center, enforce the size of overall contact region to not be big
- which fingers and surfaces support the a single main object of interaction
- whether the grasp is pinch, wrap, rest, side-contact, or stabilizing contact
- for wrap grasp, carefully reason whether only fingers, fingers with palm at finger bases, or fingers with palm at finger bases with palm is interacting
- subtle or partially occluded support regions
- physically plausible contact on surfaces that may be less visible due to camera angle or occlusion
- fingers are ordered in thumb, index, middle, ring, pinky and each finger is not in contact is finger is far from object
- object shapes are diverse, so we should reason based on their size and orientation compared to hand and reason about interaction
- background, wall, sky color scheme can be similar with object color. please isolate only the object from background and reason object position compared to hand
- although finger is bent towards object, it does not mean that finger is in contact.
- grasp can vary across scenarios. for example, pen can be held by thumb and pinky fingers if necessary even if it is often held with thumb, index, and middle fingers.
- start reasoning from thumb and pinky finger, then middle finger, and then ring and index finger. each end of the end should be reasoned first and fingers in between should be reasoned naturally based on them.
- reason about the length of each finger and height of the object relative to fingers and hand. if object is far from the hand center but object is supported by fingers, then support is done in small fingers.
- if palm center is in contact, precisely reason about whether proximal, middle, distal segment of palm center is in contact.

Output free-form text only.
""".strip()

part_stage_prompt_text = """
Predict which hand parts are in contact for the current sample.

Use:
- Image 1 is an image of hand-object interaction
- Image 2 is a multi-view rendering of hand part segmentation with part index visualized on top of the rendering

Rules:
- before deciding contact parts, reason about camera viewpoint relative to the right hand
- identify whether the hand is viewed mainly from palmar side, dorsal side, radial side, ulnar side, or an oblique mixed angle
- identify which regions are visible, self-occluded, object-occluded, or foreshortened
- use this viewpoint reasoning so that contact is not assigned only to the most visible surface
- infer physically supported and occluded contact when justified by hand pose, object placement, and viewing angle
- reason about the distance between object center and hand center and if object center is far from hand center, enforce the size of overall contact region to not be big
- examine if thumb is wrapping index and middle finger or directly pinching pen or pencil like object and if thumb is wrapping index and middle finger, it suggests that hand is wrapping the object deep into hand
- for pen or pencil like object, examine first about webspace and finger base
- for pen or pencil like object, examine if any webspace, palm at finger base is involved and which in-between regions are involved between finger pairs
- for pen or pencil like object, examine thenar at the end as thenar is not main support region for the object type
- for pen or pencil like object, examine main fingers and hand part including palm center region that support the object based on the object trajectory
- for pen or pencil like object, predict the adjacent hand parts (of the parts predicted as contact) as contact - especially in palm
- for pen or pencil like object, reason about contact with palm at finger base and palmar center
- for pen or pencil like object, examine the person is doing abnormal grasping


- output exactly one JSON object
- output format must be {"contact_parts":[part_a_name, part_b_name, ...]}
- use only part names provided in the text
- include any part with clear, partial, subtle, stabilizing, side, grazing, or occluded contact
- important: the dense contact ground truth is threshold-based in 3D, so for thin finger regions, contact on one surface orientation often also produces annotation on other anatomically corresponding orientations of the same finger segment
- this may include palmar-to-dorsal, dorsal-to-palmar, radial-to-ulnar, or ulnar-to-radial spread when plausible
- therefore, if a thin finger segment or fingertip is clearly in contact on one orientation, also consider the anatomically corresponding related orientations of that same thin finger region as contact when such threshold-based overlap is plausible
- apply this orientation-spread prior mainly to thin finger regions, not aggressively to broad palm regions
- do not output an empty list unless you are highly certain that the right hand has absolutely no contact
- no explanation
""".strip()

dense_stage_prompt_text = """
Predict dense binary contact only for the selected contact parts of the current sample.

Use:
- Image 1 is an image of hand-object interaction
- Image 2 has two rows with row 1: a multi-view rendering of hand part segmentation with part index visualized on top of the rendering, row 2: a multi-view rendering of hand part segmentation with part-wise vertex grid

Rules:
- before predicting dense contact, reason about camera viewpoint relative to the right hand
- identify whether the hand is viewed mainly from palmar side, dorsal side, radial side, ulnar side, or an oblique mixed angle
- identify which selected parts are clearly visible, partially visible, self-occluded, or hidden by the object
- use this viewpoint reasoning so that dense contact is physically plausible rather than only concentrated on the most visible surface
- preserve cross-part continuity when adjacent selected parts plausibly belong to one continuous support region
- avoid unnecessary fragmentation across neighboring selected parts when the hand pose and object support suggest one connected contact region
- also avoid unrealistically flooding broad palm or dorsal regions without image or geometric justification
- reason about the distance between object center and hand center and if object center is far from hand center, enforce the size of overall contact region to not be big
- for pen or pencil like object, spread the contact area within each part - especially in palm

- output exactly one JSON object
- include only the selected parts
- each value must be 0 or 1
- each grid must exactly match the provided num_rows and row_lengths text specification
- important: the target dense contact annotation is threshold-based in 3D rather than purely visible surface touch
- therefore, for thin finger parts, contact on one surface orientation may also produce annotation on other anatomically corresponding orientations of the same thin finger region due to the 3D distance threshold
- this may include palmar-to-dorsal, dorsal-to-palmar, radial-to-ulnar, or ulnar-to-radial spread when plausible
- reflect this threshold-based annotation behavior in the output when plausible
- especially for fingers, do not be overly conservative about orientation-spread contact if the same thin finger segment is holding, pressing, or stabilizing the object
- apply this orientation-spread threshold prior mainly to thin finger regions, and use it more cautiously for broad palm regions
- keep the contact spatially coherent and anatomically corresponding across related orientations of the same finger segment when such threshold-based overlap is likely
- no explanation
""".strip()


# simple segmentation for stage 1
with open(os.path.join(cfg.MODEL.prompt_data_path, "mano_part_segmentation_simple.png"), "rb") as f:
    seg_simple_base64 = base64.b64encode(f.read()).decode("utf-8")

# dense/grid-aware segmentation for stage 2
with open(os.path.join(cfg.MODEL.prompt_data_path, "mano_part_segmentation.png"), "rb") as f:
    seg_dense_base64 = base64.b64encode(f.read()).decode("utf-8")

# Grid shape info (source of truth for num_rows / row_lengths)
with open(os.path.join(cfg.MODEL.prompt_data_path, "part_wise_grid_shape_index.json"), "r") as f:
    grid_shape_info = json.load(f)

# Part-wise vertex grid (used only for final vertex mapping)
with open(os.path.join(cfg.MODEL.prompt_data_path, "part_wise_grid.json"), "r") as f:
    part_wise_grid = json.load(f)

validate_shape_consistency_between_grid_files(
    grid_shape_info=grid_shape_info,
    part_wise_grid=part_wise_grid,
)

with open(os.path.join(cfg.MODEL.prompt_data_path, "hand_part_adjacency.json"), "r") as f:
    hand_part_adjacency = json.load(f)

contact_renderer = ContactRenderer()
vertex_neighbors = build_vertex_neighbors_from_faces(
    contact_renderer.hand_model_mano.faces,
    num_vertices=778,
)
############# Load Prompts #############



output_path = os.path.join("experiments_test", run_id)
os.makedirs(output_path, exist_ok=True)
contact_vis_dir = os.path.join(output_path, f"{agent_cfg['save_name']}_contact_vis")
contact_gt_vis_dir = os.path.join(output_path, "contact_gt_vis")
os.makedirs(contact_vis_dir, exist_ok=True)
os.makedirs(contact_gt_vis_dir, exist_ok=True)
logger.info(f"Output dir: {output_path}")

total_cont_pre = 0.0
total_cont_rec = 0.0
total_cont_f1 = 0.0

for idx, data in test_iterator:
    ############# Run ChatGPT #############
    sample_id = data['meta_info']['sample_id'][0]

    # Encode orig image with fixed normalization for LLM
    crop_img = data['meta_info']['crop_img'][0].detach().cpu().numpy()[..., ::-1]
    img_base64 = encode_llm_image(crop_img, size=256, jpeg_quality=90)

    chatgpt_model_type = agent_cfg["api_model"]
    chatgpt_save_name = agent_cfg["save_name"]

    stage0_response, reasoning_text = request_interaction_reasoning(
        chatgpt=chatgpt,
        model_name=chatgpt_model_type,
        img_base64=img_base64,
        prompt_text=stage0_prompt_text,
    )

    part_response, contact_parts, part_raw_output, reasoning_text = request_part_contact_prediction(
        chatgpt=chatgpt,
        model_name=chatgpt_model_type,
        img_base64=img_base64,
        seg_base64=seg_simple_base64,
        prompt_text=part_stage_prompt_text,
        grid_shape_info=grid_shape_info,
        max_trials=2,
        reasoning_text=reasoning_text,
    )

    use_threshold_orientation_part_prior = True
    use_adjacency_part_prior = True

    contact_parts_before_any_prior = list(contact_parts)

    if use_threshold_orientation_part_prior:
        contact_parts = augment_contact_parts_with_threshold_orientation_prior(
            contact_parts=contact_parts,
            grid_shape_info=grid_shape_info,
        )

    contact_parts_before_adjacency_prior = list(contact_parts)

    if use_adjacency_part_prior:
        contact_parts = augment_contact_parts_with_adjacency_prior(
            contact_parts=contact_parts,
            adjacency_dict=hand_part_adjacency,
            min_selected_neighbors=2,
            max_added_parts=4,
            use_same_finger_bonus=True,
        )

    dense_response, part_wise_grid_out, dense_raw_output = request_dense_contact_prediction(
        chatgpt=chatgpt,
        model_name=chatgpt_model_type,
        img_base64=img_base64,
        seg_base64=seg_dense_base64,
        prompt_text=dense_stage_prompt_text,
        selected_parts=contact_parts,
        grid_shape_info=grid_shape_info,
        reasoning_text=reasoning_text,
        adjacency_dict=hand_part_adjacency,
        max_trials=4,
    )

    save_chatgpt_out_path = os.path.join(
        output_path, f"{chatgpt_save_name}_response", f"{sample_id}.json"
    )
    os.makedirs(os.path.dirname(save_chatgpt_out_path), exist_ok=True)

    use_within_part_vertex_refinement = True

    chatgpt_out = {
        "sample_id": sample_id,
        "stage0_reasoning": {
            "text": reasoning_text
        },
        "stage1_part_contact": {
            "id": part_response.id if part_response is not None else None,
            "model": part_response.model if part_response is not None else chatgpt_model_type,
            "created_at": part_response.created_at if part_response is not None else None,
            "prompt": part_stage_prompt_text,
            "output_text": part_response.output_text if part_response is not None else None,
            "validated_output_text": part_raw_output,
            "contact_parts": contact_parts,
            "used_threshold_orientation_part_prior": use_threshold_orientation_part_prior,
            "contact_parts_before_any_prior": contact_parts_before_any_prior,
            "contact_parts_before_adjacency_prior": contact_parts_before_adjacency_prior,
            "used_adjacency_part_prior": use_adjacency_part_prior,
            "contact_parts_added_by_adjacency_prior": [
                p for p in contact_parts if p not in contact_parts_before_adjacency_prior
            ],
            "usage": {
                "input_tokens": part_response.usage.input_tokens if (part_response is not None and part_response.usage is not None) else None,
                "output_tokens": part_response.usage.output_tokens if (part_response is not None and part_response.usage is not None) else None,
                "total_tokens": part_response.usage.total_tokens if (part_response is not None and part_response.usage is not None) else None,
            }
        },
        "stage2_dense_contact": {
            "id": dense_response.id if dense_response is not None else None,
            "model": dense_response.model if dense_response is not None else chatgpt_model_type,
            "created_at": dense_response.created_at if dense_response is not None else None,
            "prompt": dense_stage_prompt_text,
            "output_text": dense_response.output_text if dense_response is not None else None,
            "validated_output_text": dense_raw_output,
            "dense_parts": part_wise_grid_out,
            "used_within_part_vertex_refinement": use_within_part_vertex_refinement,
            "num_selected_parts": len(contact_parts),
            "num_dense_parts_returned": len(part_wise_grid_out),
            "missing_selected_parts_after_stage2": [p for p in contact_parts if p not in part_wise_grid_out],
            "used_dense_full_one_fallback_due_to_selected_parts": (
                len(contact_parts) > 0 and
                len(part_wise_grid_out) == len(contact_parts) and
                all(
                    all(all(v == 1 for v in row) for row in part_wise_grid_out[p])
                    for p in contact_parts
                    if p in part_wise_grid_out
                )
            ),
            "usage": {
                "input_tokens": dense_response.usage.input_tokens if (dense_response is not None and dense_response.usage is not None) else None,
                "output_tokens": dense_response.usage.output_tokens if (dense_response is not None and dense_response.usage is not None) else None,
                "total_tokens": dense_response.usage.total_tokens if (dense_response is not None and dense_response.usage is not None) else None,
            }
        }
    }

    vertex_contact_out = build_vertex_contact_from_part_grids_dict_simple(
        pred_data=part_wise_grid_out,
        part_wise_grid=part_wise_grid,
        num_vertices=778,
    ).astype(np.float32)

    if use_within_part_vertex_refinement:
        vertex_contact_out = refine_vertex_contact_within_parts(
            vertex_contact=vertex_contact_out,
            pred_data=part_wise_grid_out,
            part_wise_grid=part_wise_grid,
            vertex_neighbors=vertex_neighbors,
            num_iters=1,
            fill_neighbor_thr=3,
            remove_neighbor_thr=0,
        )

        vertex_contact_out = refine_vertex_contact_across_adjacent_parts(
            vertex_contact=vertex_contact_out,
            pred_data=part_wise_grid_out,
            part_wise_grid=part_wise_grid,
            hand_part_adjacency=hand_part_adjacency,
            vertex_neighbors=vertex_neighbors,
            fill_neighbor_thr=2,
        )

    save_contact_out_path = os.path.join(
        output_path, f"{chatgpt_save_name}_contact_out_binary", f"{sample_id}.npy"
    )
    os.makedirs(os.path.dirname(save_contact_out_path), exist_ok=True)
    np.save(save_contact_out_path, vertex_contact_out)

    save_contact_vis_path = os.path.join(contact_vis_dir, f"{sample_id}.jpg")
    save_contact_gt_vis_path = os.path.join(contact_gt_vis_dir, f"{sample_id}.jpg")
    contact_rend_pred = contact_renderer.render_contact(
        crop_img, vertex_contact_out
    )
    if not cv2.imwrite(save_contact_vis_path, contact_rend_pred):
        raise RuntimeError(f"Failed to write contact visualization to {save_contact_vis_path}")

    contact_rend_gt = contact_renderer.render_contact(
        crop_img, data['targets_data']['contact_data']['contact_h'][0]
    )
    if not cv2.imwrite(save_contact_gt_vis_path, contact_rend_gt):
        raise RuntimeError(f"Failed to write contact GT visualization to {save_contact_gt_vis_path}")

    outputs = {'contact_out': vertex_contact_out}
    ############# Run ChatGPT #############

    ############## Evaluation ###############
    # Compute evaluation metrics
    eval_out = evaluation(
        outputs,
        data['targets_data'],
        data['meta_info'],
        mode='test',
        thres=0.5 # The LLM outputs 0 or 1 anyway, so this does not matter.
    )
    for key in [*eval_out]:
        eval_result[key][idx] = eval_out[key]

    # Hand Contact Estimator (HCE)
    total_cont_pre = np.mean([x if x is not None else 0.0 for x in eval_result['cont_pre'][:idx + 1]])
    total_cont_rec = np.mean([x if x is not None else 0.0 for x in eval_result['cont_rec'][:idx + 1]])
    total_cont_f1 = np.mean([x if x is not None else 0.0 for x in eval_result['cont_f1'][:idx + 1]])
    ############## Evaluation ###############

    eval_out = make_json_serializable(eval_out)

    chatgpt_out["evaluation"] = {
        "cont_pre": eval_out.get("cont_pre", None),
        "cont_rec": eval_out.get("cont_rec", None),
        "cont_f1": eval_out.get("cont_f1", None),
        "eval_threshold": 0.5,
    }

    # save full chatgpt output (with eval)
    with open(save_chatgpt_out_path, "w", encoding="utf-8") as f:
        json.dump(make_json_serializable(chatgpt_out), f, indent=2, ensure_ascii=False)

    # save eval separately
    save_eval_out_path = os.path.join(
        output_path, f"{chatgpt_save_name}_eval_out", f"{sample_id}.json"
    )
    os.makedirs(os.path.dirname(save_eval_out_path), exist_ok=True)

    with open(save_eval_out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "sample_id": sample_id,
                "eval_out": eval_out,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    logger.info(f"C-Pre: {total_cont_pre:.3f} | C-Rec: {total_cont_rec:.3f} | C-F1: {total_cont_f1:.3f}")
############################### Test Loop ###############################


logger.info('Test finished!!!!')
logger.info(f"Final Results --- C-Pre: {total_cont_pre:.3f} | C-Rec: {total_cont_rec:.3f} | C-F1: {total_cont_f1:.3f}")
