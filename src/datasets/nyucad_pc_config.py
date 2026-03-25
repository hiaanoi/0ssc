import os
import os.path as osp
import yaml
import numpy as np
from collections import namedtuple
from src.datasets import IGNORE_LABEL as IGNORE
# 导入项目根目录（pyroot文件定义的项目根路径）
import pyrootutils


########################################################################
#                         Download information                         #
########################################################################

NYUCAD_URL = "https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html"
NYUCAD_TRAINVAL_ZIP_NAME = None
NYUCAD_TEST_ZIP_NAME = None
NYUCAD_UNZIP_NAME = "nyucad_pc"

# YAML文件绝对路径（基于项目根目录，无需dataset类参与）
PROJECT_ROOT = pyrootutils.setup_root(
    search_from=__file__,  # 从当前文件开始向上搜索
    indicator=[".project-root"],  # 识别项目根目录的标志文件/文件夹
    pythonpath=True,  # 将项目根目录加入Python路径
    dotenv=True       # 可选：加载.env文件（无需可删）
)
TRAIN_YAML_PATH = osp.join(PROJECT_ROOT, "data", "nyucad_pc", "train_database.yaml")
TEST_YAML_PATH = osp.join(PROJECT_ROOT, "data", "nyucad_pc", "test_database.yaml")


########################################################################
#                              Data splits                             #
########################################################################

def _read_scene_names_from_yaml(yaml_path: str) -> list:
    """从YAML文件中读取所有scene_name，直接在config中执行"""
    if not osp.exists(yaml_path):
        raise FileNotFoundError(f"NYUCAD YAML文件不存在：{yaml_path}")
    
    with open(yaml_path, 'r', encoding='utf-8') as f:
        yaml_data = yaml.safe_load(f) or []
    
    # 提取所有scene_name（与KITTI的WINDOWS结构完全一致）
    return [item['scene_name'] for item in yaml_data if 'scene_name' in item]

# 直接在config中预定义WINDOWS（无需dataset类动态修改）
TRAIN_SCENES = _read_scene_names_from_yaml(TRAIN_YAML_PATH)
TEST_SCENES = _read_scene_names_from_yaml(TEST_YAML_PATH)
# 验证集从训练集取前10%（可根据需求调整）
VAL_SCENES = TRAIN_SCENES[:len(TRAIN_SCENES)//10]

WINDOWS = {
    'train': TRAIN_SCENES,
    'val': [],  # use val_on_test=True in config; test split serves as val
    'test': TEST_SCENES
}

SEQUENCES = {
    k: list(set(osp.dirname(x) for x in v)) for k, v in WINDOWS.items()
}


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

# 核心标签定义：对齐KITTI模板，有效trainId从0开始连续编号（关键修改）
labels = [
    #        name            id   nyuId   trainId   category      catId   hasInstances   ignoreInEval   ignoreInInst   color
    Label(  'ceiling'       ,  1 ,    1 ,        0 , 'structure'  , 1     , False        , False        , True         , (214,  38,  40) ),  # 1 ceiling → trainId=0
    Label(  'floor'         ,  2 ,    2 ,        1 , 'structure'  , 1     , False        , False        , True         , ( 43, 160,   4) ),  # 2 floor → trainId=1
    Label(  'wall'          ,  3 ,    3 ,        2 , 'structure'  , 1     , False        , False        , True         , (158, 216, 229) ),  # 3 wall → trainId=2
    Label(  'window'        ,  4 ,    4 ,        3 , 'structure'  , 1     , True         , False        , False        , (114, 158, 206) ),  # 4 window → trainId=3
    Label(  'chair'         ,  5 ,    5 ,        4 , 'furniture'  , 2     , True         , False        , False        , (204, 204,  91) ),  # 5 chair → trainId=4
    Label(  'bed'           ,  6 ,    6 ,        5 , 'furniture'  , 2     , True         , False        , False        , (255, 186, 119) ),  # 6 bed → trainId=5
    Label(  'sofa'          ,  7 ,    7 ,        6 , 'furniture'  , 2     , True         , False        , False        , (147, 102, 188) ),  # 7 sofa → trainId=6
    Label(  'table'         ,  8 ,    8 ,        7 , 'furniture'  , 2     , True         , False        , False        , ( 30, 119, 181) ),  # 8 table → trainId=7
    Label(  'tvs'           ,  9 ,    9 ,        8 , 'electronic' , 3     , True         , False        , False        , (188, 188,  33) ),  # 9 tvs → trainId=8
    Label(  'furn'          , 10 ,   10 ,        9 , 'furniture'  , 2     , True         , False        , False        , (255, 127,  12) ),  # 10 furn → trainId=9
    Label(  'objects'       , 11 ,   11 ,       10 , 'object'     , 4     , True         , False        , False        , (196, 175, 214) ),  # 11 objects → trainId=10
]

# labels = [
#     #        name            id   nyuId   trainId   category      catId   hasInstances   ignoreInEval   ignoreInInst   color
#     Label(  'ceiling'       ,  1 ,    1 ,   IGNORE , 'structure'  , 1     , False        , False        , True         , (214,  38,  40) ),  # 1 ceiling → trainId=0
#     Label(  'floor'         ,  2 ,    2 ,   IGNORE , 'structure'  , 1     , False        , False        , True         , ( 43, 160,   4) ),  # 2 floor → trainId=1
#     Label(  'wall'          ,  3 ,    3 ,   IGNORE , 'structure'  , 1     , False        , False        , True         , (158, 216, 229) ),  # 3 wall → trainId=2
#     Label(  'window'        ,  4 ,    4 ,        0 , 'structure'  , 1     , True         , False        , False        , (114, 158, 206) ),  # 4 window → trainId=3
#     Label(  'chair'         ,  5 ,    5 ,        1 , 'furniture'  , 2     , True         , False        , False        , (204, 204,  91) ),  # 5 chair → trainId=4
#     Label(  'bed'           ,  6 ,    6 ,   IGNORE , 'furniture'  , 2     , True         , False        , False        , (255, 186, 119) ),  # 6 bed → trainId=5
#     Label(  'sofa'          ,  7 ,    7 ,        2 , 'furniture'  , 2     , True         , False        , False        , (147, 102, 188) ),  # 7 sofa → trainId=6
#     Label(  'table'         ,  8 ,    8 ,   IGNORE , 'furniture'  , 2     , True         , False        , False        , ( 30, 119, 181) ),  # 8 table → trainId=7
#     Label(  'tvs'           ,  9 ,    9 ,        3 , 'electronic' , 3     , True         , False        , False        , (188, 188,  33) ),  # 9 tvs → trainId=8
#     Label(  'furn'          , 10 ,   10 ,        4 , 'furniture'  , 2     , True         , False        , False        , (255, 127,  12) ),  # 10 furn → trainId=9
#     Label(  'objects'       , 11 ,   11 ,        5 , 'object'     , 4     , True         , False        , False        , (196, 175, 214) ),  # 11 objects → trainId=10
# ]


# 快速查找字典：完全对齐KITTI模板（保留reversed逻辑，兼容重复trainId场景）
NAME2LABEL = {label.name: label for label in labels}
ID2LABEL = {label.id: label for label in labels}
TRAINID2LABEL = {label.trainId: label for label in reversed(labels)}  # 对齐KITTI的reversed逻辑
NYUID2LABEL = {label.nyuId: label for label in labels}
CATEGORY2LABELS = {}
for label in labels:
    CATEGORY2LABELS.setdefault(label.category, []).append(label)

# 类别数量与映射：完全对齐KITTI模板（核心修改）
NYUCAD_NUM_CLASSES = len(TRAINID2LABEL)  # 有效类别数=11（trainId 0~10）
INV_OBJECT_LABEL = {k: TRAINID2LABEL[k].name for k in range(NYUCAD_NUM_CLASSES)}  # 遍历0~10
OBJECT_COLOR = np.asarray([TRAINID2LABEL[k].color for k in range(NYUCAD_NUM_CLASSES)])
OBJECT_LABEL = {name: i for i, name in INV_OBJECT_LABEL.items()}
_max_id = max(label.id for label in labels)
ID2TRAINID = np.full(_max_id + 1, NYUCAD_NUM_CLASSES, dtype=np.int64)  # unmapped → ignore
for label in labels:
    ID2TRAINID[label.id] = label.trainId
TRAINID2ID = np.asarray([TRAINID2LABEL[c].id for c in range(NYUCAD_NUM_CLASSES)] + [0])  # 补充忽略标签ID=0
CLASS_NAMES = [INV_OBJECT_LABEL[i] for i in range(NYUCAD_NUM_CLASSES)] + ['ignored']
CLASS_COLORS = np.append(OBJECT_COLOR, np.zeros((1, 3), dtype=np.uint8), axis=0)  # 对齐KITTI的append方式

# 实例/全景分割配置：完全对齐KITTI模板
MIN_OBJECT_SIZE = 50
THING_CLASSES = [label.trainId for label in labels if not label.ignoreInInst]
STUFF_CLASSES = [i for i in range(NYUCAD_NUM_CLASSES) if i not in THING_CLASSES]