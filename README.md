# pairwise-sprite2d-normal-light

## 领域

游戏、图形与多媒体

## 主题

2D 精灵法线光照与动态遮挡

## 说明

图集页绑定、世界空间衰减、轮廓代际。

初始状态下 `graphics/sprite2d.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
