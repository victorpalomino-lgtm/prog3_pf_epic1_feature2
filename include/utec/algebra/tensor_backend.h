#ifndef PROG3_PF_EPIC1_FEATURE2_V2026_1_UTEC_ALGEBRA_TENSOR_BACKEND_H
#define PROG3_PF_EPIC1_FEATURE2_V2026_1_UTEC_ALGEBRA_TENSOR_BACKEND_H

#include <Eigen/Dense>
#include <vector>
#include <stdexcept>
#include "shape.h"

namespace utec::tf {

template <typename T>
class Tensor {
public:
    Tensor()= default;

    //reserva memoria segun el shape y lo inicializa en 0
    explicit Tensor(const Shape& shape) : shape_(shape), data_((int)shape.numel()) {
        data_.setZero();
    }


    //fabrica de tensores en cero
    static Tensor zeros(const Shape& shape) {
        return Tensor(shape);
    }



    //fabrica de tensores en uno
    static Tensor ones(const Shape& shape) {
        Tensor out(shape);
        out.data_.setOnes();
        return out;
    }


    //crea tensor desde un vector de datos
    static Tensor from_data(const Shape& shape, const std::vector<T>& values) {
        if (values.size()!= shape.numel()) {
            throw std::invalid_argument("cantidad de datos incompatible");
        }

        Tensor out(shape);

        for (int i = 0; i < (int)values.size(); i++) {
            out.data_(i)= values[i];
        }

        return out;
    }

    [[nodiscard]] const Shape& shape() const { return shape_; }

    [[nodiscard]] size_t rank() const { return shape_.rank(); }

    [[nodiscard]] size_t numel() const { return shape_.numel(); }

    //para escribir: tensor(i, j) = valor
    template <typename... Ix>
    T& operator()(Ix... indices) {
        std::vector<int> idx= { (int)indices... };

        return data_((int)indice_plano(idx));
    }

    //para leer: valor = tensor(i, j)
    template <typename... Ix>
    const T& operator()(Ix... indices) const {
        std::vector<int> idx= { (int)indices... };
        return data_((int)indice_plano(idx));
    }

    //cambia el shape sin tocar los datos (como numpy.reshape)
    Tensor reshape(const Shape& nuevo_shape) const {
        if (nuevo_shape.numel()!=numel()) {
            throw std::invalid_argument("reshape incompatible");
        }

        Tensor out= *this;
        out.shape_= nuevo_shape;
        return out;

    }



    //suma elemento a elemento
    Tensor operator+(const Tensor& other) const {
        if (!(shape_==other.shape_)) {
            throw std::invalid_argument("shapes incompatibles");
        }

        Tensor out(shape_);
        out.data_= data_+ other.data_;
        return out;
    }

    //resta elemento a elemento
    Tensor operator-(const Tensor& other) const {
        if (!(shape_==other.shape_)) {
            throw std::invalid_argument("shapes incompatibles");
        }

        Tensor out(shape_);
        out.data_= data_- other.data_;
        return out;
    }


    // multiply elemento a elemento

    Tensor operator*(const Tensor& other) const {
        if (!(shape_==other.shape_)) {
            throw std::invalid_argument("shapes incompatibles");
        }

        Tensor out(shape_);
        out.data_=data_ *other.data_;
        return out;
    }

private:
    Shape shape_;
    Eigen::Array<T, Eigen::Dynamic, 1> data_;

    //convierte (i, j, k...) a posicion lineal con row-major
    [[nodiscard]] size_t indice_plano(const std::vector<int>& indices) const {
        if (indices.size()!= shape_.rank()) {
            throw std::invalid_argument("rank incompatible");
        }
        size_t idx_final= 0;
        size_t salto= 1;

        for (int i = (int)shape_.rank() - 1; i >= 0; i--) {
            if (indices[i]<0 || indices[i]>=shape_[i]) {
                throw std::out_of_range("indice fuera de rango");
            }

            idx_final+= (size_t)indices[i]*salto;
            salto*= (size_t)shape_[i];
        }
        return idx_final;
    }
};

}

#endif //PROG3_PF_EPIC1_FEATURE2_V2026_1_UTEC_ALGEBRA_TENSOR_BACKEND_H