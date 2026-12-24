"""Leg name tables hard-coded in the original 11_merge_urdf_legs.py (Rajagopal model).

The names generated from the built-in config must equal these, in order.
"""

LEG_LINK_NAMES = ['femur_r',
 'femur_l',
 'tibia_r',
 'tibia_l',
 'talus_r',
 'talus_l',
 'calcn_r',
 'calcn_l',
 'toes_r',
 'toes_l']

LEG_AUX_LINK_PATTERNS = ['hip_[rl]_intermediate_[123]',
 'walker_knee_[rl]_intermediate_[123]',
 'patellofemoral_[rl]_intermediate_[123]',
 'ankle_[rl]_frame',
 'subtalar_[rl]_frame',
 'mtp_[rl]_frame']

PATELLA_LINK_PATTERNS = ['patella_[rl]', 'patellofemoral_[rl]_intermediate_[123]']

PATELLA_JOINT_PATTERNS = ['patellofemoral_[rl]_rotation[123]', 'patellofemoral_[rl]_childfix']

LEG_JOINT_PATTERNS = ['hip_[rl]_rotation[123]',
 'hip_[rl]_childfix',
 'walker_knee_[rl]_rotation[123]',
 'walker_knee_[rl]_childfix',
 'patellofemoral_[rl]_rotation[123]',
 'patellofemoral_[rl]_childfix',
 'ankle_[rl]',
 'ankle_[rl]_childfix',
 'subtalar_[rl]',
 'subtalar_[rl]_childfix',
 'mtp_[rl]',
 'mtp_[rl]_childfix']

LEFT_MATCHING_JOINT = {'hip_r_rotation1': 'hip_l_rotation1',
 'hip_r_rotation2': 'hip_l_rotation2',
 'hip_r_rotation3': 'hip_l_rotation3',
 'hip_r_childfix': 'hip_l_childfix',
 'walker_knee_r_rotation1': 'walker_knee_l_rotation1',
 'walker_knee_r_rotation2': 'walker_knee_l_rotation2',
 'walker_knee_r_rotation3': 'walker_knee_l_rotation3',
 'walker_knee_r_childfix': 'walker_knee_l_childfix',
 'ankle_r': 'ankle_l',
 'ankle_r_childfix': 'ankle_l_childfix',
 'subtalar_r': 'subtalar_l',
 'subtalar_r_childfix': 'subtalar_l_childfix',
 'mtp_r': 'mtp_l',
 'mtp_r_childfix': 'mtp_l_childfix'}

NAME_MAP = {'femur_r': 'femur_c',
 'tibia_r': 'tibia_c',
 'talus_r': 'talus_c',
 'calcn_r': 'calcn_c',
 'toes_r': 'toes_c',
 'hip_r_intermediate_1': 'hip_c_intermediate_1',
 'hip_r_intermediate_2': 'hip_c_intermediate_2',
 'hip_r_intermediate_3': 'hip_c_intermediate_3',
 'walker_knee_r_intermediate_1': 'walker_knee_c_intermediate_1',
 'walker_knee_r_intermediate_2': 'walker_knee_c_intermediate_2',
 'walker_knee_r_intermediate_3': 'walker_knee_c_intermediate_3',
 'ankle_r_frame': 'ankle_c_frame',
 'subtalar_r_frame': 'subtalar_c_frame',
 'mtp_r_frame': 'mtp_c_frame',
 'hip_r_rotation1': 'hip_c_rotation1',
 'hip_r_rotation2': 'hip_c_rotation2',
 'hip_r_rotation3': 'hip_c_rotation3',
 'hip_r_childfix': 'hip_c_childfix',
 'walker_knee_r_rotation1': 'walker_knee_c_rotation1',
 'walker_knee_r_rotation2': 'walker_knee_c_rotation2',
 'walker_knee_r_rotation3': 'walker_knee_c_rotation3',
 'walker_knee_r_childfix': 'walker_knee_c_childfix',
 'ankle_r': 'ankle_c',
 'ankle_r_childfix': 'ankle_c_childfix',
 'subtalar_r': 'subtalar_c',
 'subtalar_r_childfix': 'subtalar_c_childfix',
 'mtp_r': 'mtp_c',
 'mtp_r_childfix': 'mtp_c_childfix'}

RIGHT_LEG_LINKS_IN_ORDER = ['femur_r',
 'tibia_r',
 'talus_r',
 'calcn_r',
 'toes_r',
 'hip_r_intermediate_1',
 'hip_r_intermediate_2',
 'hip_r_intermediate_3',
 'walker_knee_r_intermediate_1',
 'walker_knee_r_intermediate_2',
 'walker_knee_r_intermediate_3',
 'ankle_r_frame',
 'subtalar_r_frame',
 'mtp_r_frame']

RIGHT_LEG_JOINTS_IN_ORDER = ['hip_r_rotation1',
 'hip_r_rotation2',
 'hip_r_rotation3',
 'hip_r_childfix',
 'walker_knee_r_rotation1',
 'walker_knee_r_rotation2',
 'walker_knee_r_rotation3',
 'walker_knee_r_childfix',
 'ankle_r',
 'ankle_r_childfix',
 'subtalar_r',
 'subtalar_r_childfix',
 'mtp_r',
 'mtp_r_childfix']
