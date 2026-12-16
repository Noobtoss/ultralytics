import json
from ast import literal_eval


def coreml_rtdetr(path, conf: float= 0.4, iou: float = 1.0):
    """Return an RT-DETR package with the standard Core ML detection interface."""
    import coremltools as ct
    from coremltools.models import datatypes
    from coremltools.models.neural_network import NeuralNetworkBuilder
    from ultralytics.utils.export.coreml import pipeline_coreml

    model = ct.models.MLModel(str(path), skip_model_load=True)
    spec = model.get_spec()
    names = dict(sorted(literal_eval(model.user_defined_metadata["names"]).items()))
    if len(spec.description.input) != 1 or not spec.description.input[0].type.HasField("imageType"):
        raise ValueError("RT-DETR packaging requires a static image input")
    if len(spec.description.output) != 1:
        raise ValueError("Expected one RT-DETR prediction output")
    output = spec.description.output[0]
    shape = tuple(output.type.multiArrayType.shape)
    if len(shape) != 3 or shape[0] != 1 or shape[2] != 4 + len(names):
        raise ValueError(f"Expected RT-DETR output [1, queries, {4 + len(names)}], got {shape}")
    _, queries, channels = shape
    padded_classes = ((len(names) + 79) // 80) * 80

    # RT-DETR already returns normalized center-xywh boxes and class probabilities.
    decoder = NeuralNetworkBuilder(
        [(output.name, datatypes.Array(*shape))],
        [("scores", datatypes.Array(queries, padded_classes)), ("boxes", datatypes.Array(queries, 4))],
        disable_rank5_shape_mapping=True,
        use_float_arraytype=True,
    )
    decoder.add_reshape_static("remove_batch", output.name, "predictions", [queries, channels])
    scores = "raw_scores" if padded_classes != len(names) else "scores"
    decoder.add_split_nd("split_predictions", "predictions", ["boxes", scores], axis=1, split_sizes=[4, len(names)])
    if padded_classes != len(names):  # Match Ultralytics' MLProgram NMS workaround.
        decoder.add_constant_pad(
            "pad_classes", [scores], "scores", value=0.0,
            pad_amounts=[0, 0, 0, padded_classes - len(names)],
        )
    decoded_model = ct.utils.make_pipeline(model, ct.models.MLModel(decoder.spec, skip_model_load=True))

    # Expose both threshold inputs with the shared Core ML export defaults.
    detector = pipeline_coreml(
        decoded_model, (1, padded_classes + 4, queries), metadata={"names": names},
        weights_dir=decoded_model.weights_dir, iou=iou, conf=conf, agnostic_nms=True,
    )
    pipeline = detector.get_spec()
    # Keep the detector and decoder at the top level for Xcode's compute-unit mapping.
    models = pipeline.pipeline.models
    for i, submodel in enumerate(models.pop(0).pipeline.models):
        models.insert(i, submodel)
    pipeline.description.metadata.MergeFrom(spec.description.metadata)
    for feature in pipeline.description.input[1:]:
        feature.type.isOptional = True
    metadata = pipeline.description.metadata.userDefined
    metadata["classes"] = json.dumps(list(names.values()))
    args = literal_eval(metadata.get("args", "{}"))
    args.update(nms=True, iou=iou, conf=conf, agnostic_nms=True)
    metadata["args"] = str(args)
    return ct.models.MLModel(pipeline, weights_dir=decoded_model.weights_dir, skip_model_load=True)
