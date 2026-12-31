# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Compose existing placement evidence and native pregrasp choice callbacks."""
import copy

from .after_work_live import CommittedPlacementWork
from .pregrasp_choice_live import NativePregraspChoice


def build_placement_pregrasp(config):
    from .observation_worker import ObservationWorker
    from .placement_transfer import ObservationTransferPlacement, TransferPlacement

    if not config["action_enabled"]:
        return ObservationWorker(config["observation_worker"]) if config["read_enabled"] else None
    return ObservationTransferPlacement(config) if config["read_enabled"] else TransferPlacement(config)


class PlacementPregrasp(CommittedPlacementWork):
    robotwin = None

    def __init__(self, config):
        super().__init__(config)
        self.skill_seen = set()
        self.skill_observation = None
        self.placement_observation = None
        self.placement_probe = None
        if config.get("robotwin_grasp_execute_draft"):
            from .robotwin_action_workers import RoboTwinActionWorkers
            self.robotwin = RoboTwinActionWorkers(self)
        self.pregrasp = NativePregraspChoice(config)
        # Share one outstanding-job budget and evidence lock across both phases.
        self.pregrasp.jobs = self.jobs
        self.pregrasp.lock = self.lock

    def exchange(self, session, turn, projected, call_id, attempts):
        if self.robotwin:
            # A prefetched grasp can become ready while this Actor call is still in flight.
            self.robotwin.actor_projection = turn.current_observation_id, call_id, projected["manifest"]
        reply = super().exchange(session, turn, projected, call_id, attempts)
        if self.pregrasp is not None:
            self.pregrasp.manifest = copy.deepcopy(projected["manifest"])
        return reply

    def before_action_proposed(self, session, turn, reply):
        if self.robotwin:
            if self.placement_probe:
                job = self.placement_probe[0]
                job.expired.set()
                self.placement_probe = None
                self._event(session, turn, "robotwin_placement_geometry_expired",
                            observation_id=self.placement_observation, reason="new_action_committed",
                            completed=job.future.done())
            self.robotwin.committed(session, turn, reply)

    def after_tools(self, session, turn, reply):
        super().after_tools(session, turn, reply)
        if self.robotwin and getattr(session, "last_action_step", None) == turn.step and self._native_skill_mode(session):
            return
        if self.pregrasp is not None:
            if self._native_skill_mode(session):
                if reply is not None and any(c.get("function", {}).get("name") == "grasp_plan" for c in reply.calls):
                    self._offer_skill(session, turn, preview=True)
            else:
                self.pregrasp.after_tools(session, turn, reply)

    def _native_skill_mode(self, session):
        from .robotwin_skill_draft import robotwin_surface
        return self.config.get("robotwin_grasp_execute_draft") and robotwin_surface(session)

    def _offer_skill(self, session, turn, *, preview=False):
        from .robotwin_skill_draft import offer_grasp_draft
        if turn.current_observation_id != self.skill_observation:
            self.skill_observation = turn.current_observation_id
            self.skill_seen.clear()
            self.jaw_cache = {}
        return offer_grasp_draft(self, session, turn, preview=preview)

    def before_project(self, session, turn, attempts):
        super().before_project(session, turn, attempts)
        if self.robotwin:
            self.robotwin.expire(session, turn)
        if self.pregrasp is not None:
            if self._native_skill_mode(session):
                self._offer_skill(session, turn)
            else:
                self.pregrasp.before_project(session, turn, attempts)
        if self.robotwin:
            from .robotwin_skill_draft import robotwin_surface
            if robotwin_surface(session):
                from .robotwin_placement_geometry import update_placement
                update_placement(self, session, turn)

    def cancel(self):
        if self.placement_probe:
            job = self.placement_probe[0]
            job.expired.set()
            job.future.cancel()
            self.placement_probe = None
        super().cancel()


class ObservationPlacementPregrasp(PlacementPregrasp):
    def __init__(self, config):
        from .observation_worker import ObservationWorker

        super().__init__(config)
        self.reads = ObservationWorker(config["observation_worker"])
        # Preserve each method's job pool. All callbacks share the same evidence chain.
        self.reads.lock = self.lock
        self.exchange_with_reads = self.reads.exchange

    def before_project(self, session, turn, attempts):
        sequence = session.call_sequence
        if self.robotwin and self.placement_observation != turn.current_observation_id:
            from .robotwin_placement_geometry import update_placement
            from .robotwin_skill_draft import robotwin_surface
            if robotwin_surface(session):
                update_placement(self, session, turn, launch_only=True)
        self.reads.before_project(session, turn, attempts)
        super().before_project(session, turn, attempts + session.call_sequence - sequence)

    def on_public_tool_result(self, session, event):
        self.reads.on_public_tool_result(session, event)

    def observe_effect(self, session, effect):
        self.reads.observe_effect(session, effect)
        super().observe_effect(session, effect)

    def cancel(self):
        self.reads.cancel()
        super().cancel()

    def finish(self, session):
        self.reads.finish(session)
        super().finish(session)
