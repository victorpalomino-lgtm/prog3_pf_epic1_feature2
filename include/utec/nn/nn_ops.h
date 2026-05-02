#ifndef PROG3_PF_EPIC1_FEATURE2_V2026_1_UTEC_NN_NN_OPS_H
#define PROG3_PF_EPIC1_FEATURE2_V2026_1_UTEC_NN_NN_OPS_H

#include <stdexcept>
#include "utec/algebra/shape.h"
#include "utec/algebra/tensor_backend.h"
#include "utec/algebra/tensor_ops.h"   // trae multiply, transpose2d, matmul a utec::tf::ops

namespace utec::tf {

//padding solo Valid por ahora
enum class Padding { Valid };

struct Strides {
    int rows;
    int cols;
};

namespace ops {

    //flatten_batch: aplana todo menos la dimension batch
    //ej: {2,3,3,1} -> {2,9}

    template <typename T>
    Tensor<T> flatten_batch(const Tensor<T>& x) {
        if (x.rank()< 2) {
            throw std::invalid_argument("flatten_batch necesita rank >= 2");
        }

        int batch= x.shape()[0];

        int resto= (int)x.numel()/ batch;

        return x.reshape(Shape{batch, resto});
    }


    // conv2d con padding Valid
    // input:  NHWC -> (batch, alto, ancho, canales_entrada)
    // kernel: HWIO -> (alto_k, ancho_k, canales_entrada, canales_salida)
    template <typename T>
    Tensor<T> conv2d(const Tensor<T>& input, const Tensor<T>& kernel,
                     Strides strides, Padding padding) {

        //validaciones primero
        if (strides.rows<=0 || strides.cols<=0) {
            throw std::invalid_argument("stride invalido");
        }

        if (input.rank()!=4 || kernel.rank()!=4) {
            throw std::invalid_argument("rank invalido para conv2d, necesita ser 4");
        }

        int batch= input.shape()[0];
        int in_h= input.shape()[1];

        int in_w= input.shape()[2];

        int in_c= input.shape()[3];

        int k_h= kernel.shape()[0];
        int k_w= kernel.shape()[1];

        int k_in_c= kernel.shape()[2];

        int out_c= kernel.shape()[3];

        if (in_c!= k_in_c) {
            throw std::invalid_argument("canales incompatibles entre input y kernel");
        }


        if (k_h>in_h || k_w>in_w) {
            throw std::invalid_argument("kernel mas grande que la entrada");
        }

        // formula de valid convolution
        int out_h= (in_h- k_h) / strides.rows+ 1;

        int out_w= (in_w- k_w) / strides.cols+ 1;

        auto out= Tensor<T>::zeros(Shape{batch, out_h, out_w, out_c});

        // loops de la convolucion
        for (int b = 0; b < batch; ++b) {
            for (int oh = 0; oh < out_h; ++oh) {
                for (int ow = 0; ow < out_w; ++ow) {
                    for (int oc = 0; oc < out_c; ++oc) {
                        T suma= 0;
                        int ih_inicio= oh *strides.rows;

                        int iw_inicio= ow *strides.cols;

                        for (int kh = 0; kh < k_h; ++kh) {
                            for (int kw = 0; kw < k_w; ++kw) {
                                for (int ic = 0; ic < in_c; ++ic) {
                                    suma+= input(b, ih_inicio+ kh, iw_inicio+ kw, ic)* kernel(kh, kw, ic, oc);
                                }
                            }
                        }
                        out(b, oh, ow, oc)= suma;

                    }
                }
            }
        }
        return out;
    }

} // namespace ops
} // namespace utec::tf

#endif //PROG3_PF_EPIC1_FEATURE2_V2026_1_UTEC_NN_NN_OPS_H