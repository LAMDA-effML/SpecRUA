# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Project the placement packet for the current observation."""
import json


def omit_packet(messages, step):
    matches = []
    for index, message in enumerate(messages):
        content = message.get("content")
        if isinstance(content, str) and content.startswith("Background work prepared before"):
            prefix, body = content.split("\n", 1)
            packet = json.loads(body)
            if packet["observation_step"] == step:
                matches.append((index, prefix, packet))
    if len(matches) != 1:
        raise ValueError("expected_one_current_placement_packet")
    index, prefix, packet = matches[0]
    end = index + 1 + len(packet["reads"])
    if end > len(messages):
        raise ValueError("packet_images_missing")
    for message in messages[index + 1:end]:
        content = message["content"]
        if (message["role"] != "user" or not isinstance(content, list) or not content
                or content[0].get("type") != "text"
                or "returned by vision_ground" not in content[0].get("text", "")):
            raise ValueError("packet_image_boundary_mismatch")
    return messages[:index] + messages[end:], True
