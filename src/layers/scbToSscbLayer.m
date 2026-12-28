classdef scbToSscbLayer < nnet.layer.Layer & nnet.layer.Formattable
    methods
        function layer = scbToSscbLayer(name)
            layer.Name = name;
            layer.Description = "SCB -> SSCB (L x 1)";
        end
        function Z = predict(~, X)
            L = size(X, 1);  C = size(X, 2);  B = size(X, 3);
            Z = reshape(stripdims(X), L, 1, C, B);
            Z = dlarray(Z, 'SSCB');
        end
    end
end
