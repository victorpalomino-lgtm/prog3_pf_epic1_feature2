#pragma once
#include <Eigen/Dense>
#include <vector>
#include <stdexcept>
#include "utec/algebra/shape.h"

namespace utec::tf {

template <typename T>
class Tensor {
public:
    Tensor()= default;

    //Crea el tensor y reserva memoria con Eigen
    explicit Tensor(const Shape& shape): shape_(shape), data_((int)shape.numel()) {
        data_.setZero();
    }

    static Tensor zeros(const Shape& shape) {
        return Tensor(shape);
    }


    static Tensor ones(const Shape& shape) {

        Tensor out(shape);
        out.data_.setOnes();
        return out;
    }

    //Llena el tensor desde un vector de datos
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

    //Para modificar valores
    template <typename... Ix>
    T& operator()(Ix... indices) {
        std::vector<int> idx_vec= { (int)indices... };
        return data_((int)flat_index(idx_vec));
    }

    //Para leer
    template <typename... Ix>
    const T& operator()(Ix... indices) const {

        std::vector<int> idx_vec= { (int)indices... };

        return data_((int)flat_index(idx_vec));
    }


    //Cambia la forma pero no los datos
    Tensor reshape(const Shape& new_shape) const {
        if (new_shape.numel()!= numel()) {
            throw std::invalid_argument("reshape incompatible");
        }

        Tensor out= *this; //Copiamos el tensor actual
        out.shape_= new_shape;
        return out;
    }

    //Suma elemento a elemento usando la potencia de eigen
    Tensor operator+(const Tensor& other) const {
        if (!(shape_==other.shape_)) {
            throw std::invalid_argument("shapes incompatibles");
        }

        Tensor out(shape_);
        out.data_= data_+ other.data_;
        return out;
    }
    //Resta elemento a elemento
    Tensor operator-(const Tensor& other) const {
        if (!(shape_ == other.shape_)) {
            throw std::invalid_argument("shapes incompatibles");
        }
        Tensor out(shape_);
        out.data_ = data_ - other.data_; // Eigen hace la magia
        return out;
    }

    //Opcional pero recomendado para hacer el multiply mas limpio:
    Tensor operator*(const Tensor& other) const {
        if (!(shape_ == other.shape_)) {
            throw std::invalid_argument("shapes incompatibles");
        }
        Tensor out(shape_);
        out.data_ = data_ * other.data_;
        return out;
    }


private:
    Shape shape_;
    Eigen::Array<T, Eigen::Dynamic, 1> data_;

    //Convierte indices (i, j, k, ...) a una posicion en el array lineal
    [[nodiscard]] size_t flat_index(const std::vector<int>& indices) const {
        if (indices.size()!= shape_.rank()) {
            throw std::invalid_argument("rank incompatible");
        }

        size_t index_final= 0;
        size_t salto= 1;

        //Vamos de atras para adelante segun la formula de row major
        for (int i = (int)shape_.rank() - 1; i >= 0; i--) {
            if (indices[i]<0 || indices[i]>=shape_[i]) {
                throw std::out_of_range("fuera de rango");
            }
            index_final+= (size_t)indices[i]* salto;
            salto*= (size_t)shape_[i];
        }
        return index_final;
    }
};

}