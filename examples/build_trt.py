"""MMDeploy 1.3.1 / TensorRT 8系用のONNX→engine構築例。対象実機で実行する。"""
import argparse
from pathlib import Path


def shape(value):
    result=[int(v) for v in value.split(',')]
    if len(result) != 4 or any(v < 1 for v in result):
        raise argparse.ArgumentTypeError('N,C,H,Wの正整数4個を指定してください')
    return result


def main():
    import tensorrt as trt
    from mmdeploy.backend.tensorrt import from_onnx
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('onnx',type=Path)
    p.add_argument('--input-name',default='input')
    p.add_argument('--min-shape',type=shape,required=True)
    p.add_argument('--opt-shape',type=shape,required=True)
    p.add_argument('--max-shape',type=shape,required=True)
    p.add_argument('--fp16',action='store_true')
    p.add_argument('--workspace-mib',type=int,default=512)
    p.add_argument('--out-prefix',type=Path,required=True)
    args=p.parse_args()
    if trt.__version__.split('.')[0] != '8': p.error('この例はTensorRT 8系用です')
    if not args.onnx.is_file(): p.error('ONNX not found')
    if args.out_prefix.with_suffix('.engine').exists() or Path(str(args.out_prefix)+'.engine').exists(): p.error('output already exists')
    if args.workspace_mib < 1: p.error('workspace-mib must be positive')
    if not all(a <= b <= c for a,b,c in zip(args.min_shape,args.opt_shape,args.max_shape)):
        p.error('min <= opt <= max required in every dimension')
    args.out_prefix.parent.mkdir(parents=True,exist_ok=True)
    from_onnx(str(args.onnx),str(args.out_prefix),
              {args.input_name:dict(min_shape=args.min_shape,opt_shape=args.opt_shape,max_shape=args.max_shape)},
              max_workspace_size=args.workspace_mib*(1<<20),fp16_mode=args.fp16)
    print(str(args.out_prefix)+'.engine')


if __name__ == '__main__': main()
