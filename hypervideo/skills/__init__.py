"""Skills 子系统：retrieval 阶段的可插拔程序性记忆。

每个 skill 是一个 (name, trigger_fn, executor_fn) 三元组。Router 按注册顺序
检查 trigger_fn(item)，第一个 True 的 skill 接管这道题；不命中则 fallback
到默认 Stage2 检索 + LLM 答题。

新加 skill 只需:
  from hypervideo.skills import Skill, register_skill
  @register_skill("my_skill")
  class MySkill(Skill):
      def trigger(self, item) -> bool: ...
      async def execute(self, ctx) -> Optional[dict]: ...

支持 harness 自动新增: harness 生成的 skill 写到 skills/auto/<name>.py 即可
被 load_all_skills() 拣到。
"""
from .base import Skill, SkillContext, get_registry, register_skill, load_all_skills, route_with_skills

__all__ = [
    "Skill",
    "SkillContext",
    "get_registry",
    "register_skill",
    "load_all_skills",
    "route_with_skills",
]
