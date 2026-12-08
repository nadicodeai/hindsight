from hindsight_api.engine.observation_tree import TreeObservation, build_observation_tree, visible_tree_entities


def test_filtered_tree_strips_entities_omitted_from_redacted_observation_text() -> None:
    obs_texts = [
        "Marta is away on Monday; Paolo covers orders.",
        "Marta is away on Tuesday; Paolo covers supplier calls.",
    ]
    inherited = ["Marta", "Paolo", "Dr. Bianchi"]
    observations = [
        TreeObservation(
            id=f"obs-{i}",
            text=text,
            proof_count=1,
            entities=visible_tree_entities(text, inherited, filtered=True),
            tags=["audience:company"],
        )
        for i, text in enumerate(obs_texts)
    ]

    tree = build_observation_tree(observations, "company")
    rendered = str(tree)
    assert "Dr. Bianchi" not in rendered
    assert "Bianchi" not in rendered
    assert "Marta" in rendered
    assert "Paolo" in rendered


def test_unfiltered_tree_preserves_inherited_entities() -> None:
    assert visible_tree_entities("Coverage note", ["Dr. Bianchi"], filtered=False) == ["Dr. Bianchi"]
