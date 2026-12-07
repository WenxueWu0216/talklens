import pytest

from talklens.data.labels import ami_label, icsi_label, mrda_tags


@pytest.mark.parametrize(
    "tag, expected",
    [
        ("s^aa", {"s", "aa"}),
        ("s^bk|s^aa", {"s", "bk", "aa"}),
        ("fg|s^arp", {"fg", "s", "arp"}),
        ("qy^d^rt", {"qy", "d", "rt"}),
        ("", set()),
    ],
)
def test_mrda_tag_splitting(tag, expected):
    assert mrda_tags(tag) == expected


@pytest.mark.parametrize(
    "tag, decision, expected",
    [
        ("s^aa", False, "AGREE"),
        ("s^aap", False, "AGREE"),
        ("s^ar", False, "DISAGREE"),
        ("s^arp", False, "DISAGREE"),
        ("b", False, "NONE"),  # backchannel is not agreement
        ("s^bk", False, "NONE"),  # acknowledgement is not agreement
        ("s^ba", False, "NONE"),  # assessment/appreciation
        ("s^ny", False, "NONE"),  # yes-answer
        ("s^aa", True, "DECISION"),  # decision wins over agreement
        ("s^aa|s^ar", False, "DISAGREE"),  # disagreement wins over agreement
        ("s", True, "DECISION"),
    ],
)
def test_icsi_mapping(tag, decision, expected):
    assert icsi_label(tag, decision) == expected


@pytest.mark.parametrize(
    "aps, decision, expected",
    [
        ({"POS"}, False, "AGREE"),
        ({"PART"}, False, "AGREE"),
        ({"NEG"}, False, "DISAGREE"),
        ({"UNC"}, False, "NONE"),
        ({"ELA"}, False, "NONE"),
        (set(), False, "NONE"),
        ({"NEG", "POS"}, False, "DISAGREE"),
        ({"POS"}, True, "DECISION"),
    ],
)
def test_ami_mapping(aps, decision, expected):
    assert ami_label(aps, decision) == expected
