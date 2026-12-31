# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Extract the actor context for a committed action."""
import re


def excerpt(reasoning,statement):
 if statement:return [{'kind':'final_statement','text':statement}]
 anchors=list(re.finditer(r'(?im)^\s*(?:FINAL\s+)?(?:PLAN|DECISION)\s*:',reasoning))
 if anchors:reasoning=reasoning[anchors[-1].start():]
 parts=reasoning.split('\n\n');tail=[];size=0
 for part in reversed(parts):
  if size and size+len(part)>1800:break
  tail.append(part[-1800:]);size+=len(part)
 return [{'kind':'final_reasoning','text':x} for x in reversed(tail)]
