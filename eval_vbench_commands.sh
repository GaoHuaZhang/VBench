#!/bin/bash

# 根据 dimensions 和 folders 配对关系生成的执行命令
# Base path for videos
base_path='/data0/weights/datasets/CogVideoX-5B'

# 1. subject_consistency
vbench evaluate --ngpus 4 --videos_path ${base_path}/subject_consistency --dimension subject_consistency --load_ckpt_from_local True

# 2. background_consistency
vbench evaluate --ngpus 4 --videos_path ${base_path}/scene --dimension background_consistency --load_ckpt_from_local True

# 3. aesthetic_quality
vbench evaluate --ngpus 4 --videos_path ${base_path}/overall_consistency --dimension aesthetic_quality --load_ckpt_from_local True

# 4. imaging_quality
vbench evaluate --ngpus 4 --videos_path ${base_path}/overall_consistency --dimension imaging_quality --load_ckpt_from_local True

# 5. object_class
vbench evaluate --ngpus 4 --videos_path ${base_path}/object_class --dimension object_class --load_ckpt_from_local True

# 6. multiple_objects
vbench evaluate --ngpus 4 --videos_path ${base_path}/multiple_objects --dimension multiple_objects --load_ckpt_from_local True

# 7. color
vbench evaluate --ngpus 4 --videos_path ${base_path}/color --dimension color --load_ckpt_from_local True

# 8. spatial_relationship
vbench evaluate --ngpus 4 --videos_path ${base_path}/spatial_relationship --dimension spatial_relationship --load_ckpt_from_local True

# 9. scene
vbench evaluate --ngpus 4 --videos_path ${base_path}/scene --dimension scene --load_ckpt_from_local True

# 10. temporal_style
vbench evaluate --ngpus 4 --videos_path ${base_path}/temporal_style --dimension temporal_style --load_ckpt_from_local True

# 11. overall_consistency
vbench evaluate --ngpus 4 --videos_path ${base_path}/overall_consistency --dimension overall_consistency --load_ckpt_from_local True

# 12. human_action
vbench evaluate --ngpus 4 --videos_path ${base_path}/human_action --dimension human_action --load_ckpt_from_local True

# 13. temporal_flickering
vbench evaluate --ngpus 4 --videos_path ${base_path}/temporal_flickering --dimension temporal_flickering --load_ckpt_from_local True

# 14. motion_smoothness
vbench evaluate --ngpus 4 --videos_path ${base_path}/subject_consistency --dimension motion_smoothness --load_ckpt_from_local True

# 15. dynamic_degree
vbench evaluate --ngpus 4 --videos_path ${base_path}/subject_consistency --dimension dynamic_degree --load_ckpt_from_local True

# 16. appearance_style
vbench evaluate --ngpus 4 --videos_path ${base_path}/appearance_style --dimension appearance_style --load_ckpt_from_local True
