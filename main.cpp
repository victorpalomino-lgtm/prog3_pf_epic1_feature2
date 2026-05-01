#include <iostream>
#include <vector>
#include "utec/algebra/tensor_backend.h"

using namespace std;
using namespace utec::tf;

int main() {
    cout <<"Iniciando pruebas del Proyecto (Epic 1)"<< endl;

    try {
        //Prueba de la pregunta 1 y 2
        Shape s1{2, 3};
        auto t1= Tensor<float>::zeros(s1);
        cout <<"Tensor creado con exito. Numel: "<<t1.numel() << endl;

        //Prueba de la pregunta 5 (acceso y datos)
        auto t2= Tensor<float>::from_data(Shape{2, 2}, {10, 20, 30, 40});
        cout <<"Valor en (1, 0): "<< t2(1, 0)<< " (deberia ser 30)"<< endl;

        t2(1, 0)=99; //Cambiamos un valor
        cout<<"Nuevo valor en (1, 0): "<<t2(1, 0) << endl;

        //Prueba de la pregunta 7 (suma)
        auto t3= Tensor<float>::ones(Shape{2, 2});
        auto t4= t2+ t3;
        cout <<"Suma (1, 1): " <<t4(1, 1) <<" (deberia ser 41)"<< endl;

        //Prueba de reshape
        auto t5= t4.reshape(Shape{4, 1});
        cout << "Reshape a (4, 1) funciono. Rank: " << t5.rank() << endl;

        //Prueba de error (esto deberia lanzar excepcion)
        cout << "Probando error de indices" << endl;
        try {
            t2(5, 5); //Fuera de rango
        } catch (const out_of_range& e) {
            cout <<"Atrapamos el error correctamente: "<< e.what()<< endl;
        }

        cout<<"Fin de las pruebas" << endl;

    } catch (const exception& e) {
        cout<< "Ocurrio un error inesperado: "<< e.what() << endl;
        return 1;
    }

    return 0;
}