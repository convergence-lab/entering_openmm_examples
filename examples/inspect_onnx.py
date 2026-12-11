"""ONNXの入出力と構造を調べる。数値精度の検証とは別。"""
import argparse


def main():
    import onnx
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    args = p.parse_args()
    model = onnx.load(args.model)
    onnx.checker.check_model(model)
    for kind, values in [('input',model.graph.input),('output',model.graph.output)]:
        for v in values:
            dims = [d.dim_param if d.dim_param else d.dim_value for d in v.type.tensor_type.shape.dim]
            print(kind, v.name, dims, 'dtype', v.type.tensor_type.elem_type)
    print('opsets',[(v.domain,v.version) for v in model.opset_import])
    print('custom domains',sorted({n.domain for n in model.graph.node if n.domain}))


if __name__ == '__main__': main()
