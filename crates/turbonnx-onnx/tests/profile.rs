mod common;

use common::{assert_close, t_f32};
use turbonnx_onnx::__private::onnx::{
    GraphProto, ModelProto, NodeProto, OperatorSetIdProto, ValueInfoProto,
};
use turbonnx_onnx::Session;

fn node(op: &str, name: &str, inputs: &[&str], output: &str) -> NodeProto {
    NodeProto {
        input: inputs.iter().map(|s| s.to_string()).collect(),
        output: vec![output.to_string()],
        op_type: op.to_string(),
        name: name.to_string(),
        ..Default::default()
    }
}

fn value_info(name: &str) -> ValueInfoProto {
    ValueInfoProto {
        name: name.to_string(),
        ..Default::default()
    }
}

#[test]
fn profile_has_one_timing_per_node() {
    // y = Relu(x + b) * c, with b and c initializers.
    let model = ModelProto {
        ir_version: 10,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 14,
        }],
        graph: Some(GraphProto {
            node: vec![
                node("Add", "add0", &["x", "b"], "s"),
                node("Relu", "relu0", &["s"], "r"),
                node("Mul", "mul0", &["r", "c"], "y"),
            ],
            initializer: vec![
                t_f32(&[3], vec![-2.0, 0.5, 1.0]).to_proto("b"),
                t_f32(&[3], vec![3.0, 3.0, 3.0]).to_proto("c"),
            ],
            input: vec![value_info("x")],
            output: vec![value_info("y")],
            ..Default::default()
        }),
        ..Default::default()
    };
    let session = Session::new(model).expect("Add/Relu/Mul are supported");
    let x = t_f32(&[3], vec![1.0, 1.0, 1.0]);

    let plain = session.run(vec![("x".to_string(), x.clone())]).unwrap();
    let (profiled, timings) = session.run_profiled(vec![("x".to_string(), x)]).unwrap();

    assert_eq!(profiled.len(), plain.len());
    assert_eq!(profiled[0].0, plain[0].0);
    assert_close("profiled_vs_run", &profiled[0].1, &plain[0].1, 0.0, 0.0);
    assert_close(
        "profiled_value",
        &profiled[0].1,
        &t_f32(&[3], vec![0.0, 4.5, 6.0]),
        0.0,
        0.0,
    );

    let ops: Vec<&str> = timings.iter().map(|t| t.op_type.as_str()).collect();
    assert_eq!(ops, ["Add", "Relu", "Mul"]);
    let names: Vec<&str> = timings.iter().map(|t| t.node_name.as_str()).collect();
    assert_eq!(names, ["add0", "relu0", "mul0"]);
}
