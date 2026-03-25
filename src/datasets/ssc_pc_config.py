import os
import os.path as osp
import yaml
import numpy as np
from collections import namedtuple
from src.datasets import IGNORE_LABEL as IGNORE
# 导入项目根目录（pyroot文件定义的项目根路径）
import pyrootutils

# 设置项目根目录
PROJECT_ROOT = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".project-root"],
    pythonpath=True,
    dotenv=True
)






########################################################################
#                                Labels                                #
########################################################################
# 严格对照color_map定义，0和12标签训练时不计算loss（ignoreInEval=True）
Label = namedtuple('Label', [
    'name',          # 标签名称
    'id',            # 原始ID（对应color_map的键）
    'nyuId',         # NYU官方ID（与原始ID一致）
    'trainId',       # 训练用ID（对齐KITTI模板：有效标签从0开始连续编号）
    'category',      # 类别分组
    'categoryId',    # 类别分组ID
    'hasInstances',  # 是否为实例标签（thing为True，stuff为False）
    'ignoreInEval',  # 评估/训练时是否忽略（0、12为True）
    'ignoreInInst',  # 实例分割时是否忽略
    'color'          # 可视化颜色（对应color_map的值）
])



# 核心标签定义：SSC-PC数据集标签已经是trainId格式（0-15）
# 注意：实际npy文件中的标签值就是0-15，id和trainId相同，无需映射
labels = [
    #        name            id   nyuId  trainId   category      catId  hasInstances   ignoreInEval   ignoreInInst   color
    Label(  'bathtub'      ,  0 ,    1 ,      0 , 'object'     , 1    , True         , False        , False        , (255, 128, 128) ),
    Label(  'bed'          ,  1 ,    2 ,      1 , 'furniture'  , 2    , True         , False        , False        , (255, 128,   0) ),
    Label(  'bookshelf'    ,  2 ,    3 ,      2 , 'furniture'  , 2    , True         , False        , False        , (128, 255, 128) ),
    Label(  'cabinet'      ,  3 ,    4 ,      3 , 'furniture'  , 2    , True         , False        , False        , (255,   0,   0) ),
    Label(  'celling'      ,  4 ,    5 ,      4 , 'structure'  , 3    , False        , False        , True         , (255, 255, 255) ),
    Label(  'chair'        ,  5 ,    6 ,      5 , 'furniture'  , 2    , True         , False        , False        , (  0, 128, 255) ),
    Label(  'desk'         ,  6 ,    7 ,      6 , 'furniture'  , 2    , True         , False        , False        , (128,   0,   0) ),
    Label(  'door'         ,  7 ,    8 ,      7 , 'structure'  , 3    , True         , False        , False        , (255, 255,   0) ),
    Label(  'floor'        ,  8 ,    9 ,      8 , 'structure'  , 3    , False        , False        , True         , (  0, 128,   0) ),
    Label(  'other'        ,  9 ,   10 ,      9 , 'object'     , 1    , True         , False        , False        , (  0,   0,   0) ),
    Label(  'sink'         , 10 ,   11 ,     10 , 'object'     , 1    , True         , False        , False        , (128,   0, 128) ),
    Label(  'sofa'         , 11 ,   12 ,     11 , 'furniture'  , 2    , True         , False        , False        , (255,   0, 255) ),
    Label(  'table'        , 12 ,   13 ,     12 , 'furniture'  , 2    , True         , False        , False        , (128, 128, 255) ),
    Label(  'toilet'       , 13 ,   14 ,     13 , 'object'     , 1    , True         , False        , False        , (128, 128,   0) ),
    Label(  'tv'           , 14 ,   15 ,     14 , 'electronic' , 4    , True         , False        , False        , (  0,  64, 128) ),
    Label(  'wall'         , 15 ,   16 ,     15 , 'structure'  , 3    , False        , False        , True         , (128, 255, 255) ),
]


########################################################################
#                              Data splits                             #
########################################################################
 
# SSC-PC数据集路径
SSCPC_URL = ""
SSCPC_TRAIN_YAML_PATH = osp.join(PROJECT_ROOT,"data","SSC-PC","train_database.yaml")
SSCPC_TEST_YAML_PATH = osp.join(PROJECT_ROOT,"data","SSC-PC","test_database.yaml")

def _read_scene_names_from_yaml(yaml_path: str) -> list:
    if not osp.exists(yaml_path):
        raise FileNotFoundError(f"SSC-PC YAML文件不存在: {yaml_path}")
    
    with open(yaml_path, 'r', encoding='utf-8') as f:
        yaml_data = yaml.safe_load(f) or []
    
    return [item['scene_name'] for item in yaml_data if 'scene_name' in item]

# 数据集分割
TRAIN_SCENES = _read_scene_names_from_yaml(SSCPC_TRAIN_YAML_PATH)
TEST_SCENES = _read_scene_names_from_yaml(SSCPC_TEST_YAML_PATH)
# 将 test 集分为 val (前10%) 和 test (后90%)，确保不重叠
val_split_idx = len(TEST_SCENES) // 10
VAL_SCENES = TEST_SCENES[:val_split_idx]
TEST_SCENES_SPLIT = TEST_SCENES[val_split_idx:]  # 剩余90%作为test

WINDOWS = {
    'train': TRAIN_SCENES,
    'val': [],
    'test': TEST_SCENES  # 使用分离后的test集
}
 
SEQUENCES = {
    k: list(set(osp.dirname(x) for x in v)) for k, v in WINDOWS.items()
}



########################################################################
#                        类别数量与映射                               #
########################################################################

# 类别数量
SSCPC_NUM_CLASSES = len(labels)  # 16个有效类别

# 创建映射数组
_max_id = max(label.id for label in labels)
ID2TRAINID = np.full(_max_id + 1, SSCPC_NUM_CLASSES, dtype=np.int64) # unmapped → ignore
for label in labels:
    ID2TRAINID[label.id] = label.trainId

TRAINID2ID = np.asarray([label.id for label in labels] + [0]) # 补充忽略标签ID=0

# 类别名称和颜色映射
INV_OBJECT_LABEL = {label.trainId: label.name for label in labels}
OBJECT_COLOR = np.asarray([label.color for label in labels])
OBJECT_LABEL = {name: trainId for trainId, name in INV_OBJECT_LABEL.items()}
CLASS_NAMES = [INV_OBJECT_LABEL[i] for i in range(SSCPC_NUM_CLASSES)]
CLASS_COLORS = np.append(OBJECT_COLOR, np.zeros((1, 3), dtype=np.uint8), axis=0)

# 实例分割配置
MIN_OBJECT_SIZE = 50
THING_CLASSES = [label.trainId for label in labels if not label.ignoreInInst]
STUFF_CLASSES = [i for i in range(SSCPC_NUM_CLASSES) if i not in THING_CLASSES]